# -*- coding: utf-8 -*-
"""
追问去重护栏：识别机器人"追问槽位"，并剥离已经问过的重复追问。

为什么需要它：提示词里的"同一个问题只问一次"对模型来说只是软约束，
模型看不到/记不住自己前面问过什么，就会形成"答一句 + 挂一句固定追问"的模板。
这里用规则做确定性兜底，与提示词双保险。

对外接口：
    question_slots(text)              -> 文本中以提问形式出现的追问槽位集合
    asked_slots_from_history(history) -> 从历史 assistant 消息里还原"已问过"的槽位
    strip_repeats(answer, asked)      -> (清洗后的回答, 是否删过句子)
    prompt_notes(asked)               -> 注入提示词的"禁止再问"清单
    rejected_slot(question, history)  -> 对方婉拒的是哪个条件（条件不符）
    confirmed_slot(question, history) -> 对方接受的是哪个条件（确认通过）
"""
import re

# ===== 槽位定义 =====
# slot: (触发关键词, 提问动词)  提问动词为空元组表示只看关键词
SLOT_RULES = {
    "overtime": (("加班", "出差"), ("接受", "能", "可以", "方便", "愿意", "同意")),
    "address": (("地址", "地点", "通勤", "到岗", "上班"), ("接受", "能", "可以", "方便", "过来")),
    "resume": (("简历",), ("发", "给", "方便", "一份")),
    "zhao": (("在招", "招人", "要人"), ()),
}

# 注入提示词时用人话描述
SLOT_LABEL = {
    "overtime": "对方是否接受加班和出差",
    "address": "工作地址能不能接受（通勤/到岗）",
    "resume": "请对方发一份简历",
    "zhao": "这个岗位是否还在招",
}

# 写进状态表用的短标签（给 HR 看，越短越好）
SLOT_SHORT = {
    "overtime": "加班出差",
    "address": "工作地址",
    "resume": "简历",
    "zhao": "在招确认",
}

# 按句切分，保留标点（lookbehind 不消耗字符）
_SENT_SPLIT = re.compile(r"(?<=[。！？；!?\n])")
# 句内再按逗号切成小分句，用于"前半句陈述 + 后半句追问"的情况
_FRAG_SPLIT = re.compile(r"(?<=[，,])")


def _is_question(sent: str) -> bool:
    """只有以问号结尾的中短句才算"追问"，陈述句一律不动"""
    s = sent.strip()
    if not s or s[-1] not in "？?":
        return False
    return 4 <= len(s) <= 60


def _match(sent: str, asked: set) -> set:
    """这一句命中了哪些槽位"""
    hits = set()
    for slot, (keywords, verbs) in SLOT_RULES.items():
        if slot in asked and any(k in sent for k in keywords):
            if not verbs or any(v in sent for v in verbs):
                hits.add(slot)
    return hits


def question_slots(text: str) -> set:
    """扫描一段回复，返回其中"以提问形式出现"的追问槽位"""
    slots = set()
    for sent in _SENT_SPLIT.split(text or ""):
        if not _is_question(sent):
            continue
        for slot, (keywords, verbs) in SLOT_RULES.items():
            if any(k in sent for k in keywords):
                if not verbs or any(v in sent for v in verbs):
                    slots.add(slot)
    return slots


def asked_slots_from_history(history: list) -> set:
    """从历史消息里还原已经问过哪些槽位（只看 assistant 说过的话）"""
    slots = set()
    for m in history or []:
        if isinstance(m, dict) and m.get("role") == "assistant":
            slots |= question_slots(m.get("content", ""))
    return slots


def _trim_sentence(sent: str, asked: set) -> str:
    """句内既有陈述又有追问时，只砍掉追问那半截，保留有用信息"""
    kept = []
    for frag in _FRAG_SPLIT.split(sent):
        if _match(frag, asked):
            break
        kept.append(frag)
    out = "".join(kept).strip()
    if out and out[-1] in "，,；;":
        out = out[:-1] + "。"     # "还在招的，" -> "还在招的。"
    return out


def strip_repeats(answer: str, asked: set) -> tuple:
    """删掉重复追问的部分；返回 (清洗结果, 是否删过)"""
    if not answer or not asked:
        return answer, False
    kept, removed = [], False
    for sent in _SENT_SPLIT.split(answer):
        if _is_question(sent) and _match(sent, asked):
            removed = True
            trimmed = _trim_sentence(sent, asked)
            if trimmed:
                kept.append(trimmed)
            continue
        kept.append(sent)
    return "".join(kept).strip(), removed


def prompt_notes(asked: set) -> str:
    """生成注入提示词的"已经问过、禁止再问"清单"""
    lines = [f"- 已经问过{SLOT_LABEL[s]}，不要再问第二次" for s in SLOT_RULES if s in asked]
    return "\n".join(lines)


# ===== 条件不接受（婉拒加班/出差/通勤）=====
# 与"放弃求职"（不考虑/不去了）区分开：这只是条件谈不拢，还能留口子
_NEG_RE = re.compile(
    r"不.{0,3}接受|接受不了|没法接受|不愿意|不想|不行|不方便|不太行|太远|不合适|不了", re.I
)
# 带这些词的句子是"还在犹豫/在问"，不是"拒绝"
_HESITATE_RE = re.compile(r"[？?]|吗|嘛|能不能|可不可以|是否|不知道|不确定|不清楚")
_NEG_TARGETS = {
    "overtime": ("加班", "出差"),
    "address": ("地址", "地点", "通勤", "到岗", "上班"),
}


# ===== 条件确认（对方表示接受）=====
# 只认短肯定句，搭配"机器人上一句问的是哪个条件"一起判断
_AFFIRM_RE = re.compile(
    r"^(可以|行|能|好|嗯|ok|没问题|接受|能接受|可以的|能的|都行|都可以|当然|愿意|同意|是的|对的)"
    r"[的呀哈啊了呢~～。！!，,\s]*$",
    re.I,
)


def _last_asked_slot(history: list) -> str:
    """机器人最近一句问的是哪个槽位（越靠后越优先）"""
    for m in reversed(history or []):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        slots = question_slots(m.get("content", ""))
        if slots:
            return "overtime" if "overtime" in slots else sorted(slots)[0]
    return ""


def confirmed_slot(question: str, history: list) -> str:
    """对方对机器人刚问的条件给出肯定答复 → 返回槽位名；否则空串。

    典型场景：机器人问"那加班和出差您能接受吗"，对方回"可以"。
    """
    q = (question or "").strip()
    if not q or len(q) > 12:
        return ""
    if _HESITATE_RE.search(q):                     # 反问/犹豫，不算确认
        return ""
    if re.search(r"不|没|别|难|算了|再想想", q):     # 否定或推脱
        return ""
    if not _AFFIRM_RE.match(q):
        return ""
    return _last_asked_slot(history)


def rejected_slot(question: str, history: list) -> str:
    """判断这句短否定是不是在拒绝机器人刚问的条件；是则返回槽位名，否则返回空串。

    典型场景：机器人问"能接受加班和出差吗"，对方回"不接受"。
    """
    q = (question or "").strip()
    if not q or len(q) > 20:
        return ""
    if _HESITATE_RE.search(q):   # 反问、犹豫、追问都不算拒绝
        return ""
    if not _NEG_RE.search(q):
        return ""
    # 往回看最近两条机器人消息，判断这次否定针对的是哪个条件
    checked = 0
    for m in reversed(history or []):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        text = m.get("content", "") or ""
        for slot, keywords in _NEG_TARGETS.items():
            if any(k in text for k in keywords):
                return slot
        checked += 1
        if checked >= 2:
            break
    return ""
