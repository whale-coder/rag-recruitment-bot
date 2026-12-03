# -*- coding: utf-8 -*-
"""
本地 Agent 问答服务（代替 Dify）
启动：python -m uvicorn agent_server:app --host 127.0.0.1 --port 8000
接口：POST /ask  {"question": "..."， "user": "xxx"}
"""
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI

import re
import csv
import os
import datetime

from kb_config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, TEMPERATURE,
    EMBED_MODEL, CHROMA_DIR, COLLECTION_NAME, TOP_K, SCORE_THRESHOLD,
    SYSTEM_PROMPT, ADVISOR_SYSTEM_PROMPT, REPLY_EMPTY, REPLY_FALLBACK,
    REPLY_REJECT, REPLY_NOT_MATCH, REPLY_NO_REPEAT, CANDIDATE_CSV,
)
from followup_guard import (
    asked_slots_from_history, question_slots, strip_repeats, prompt_notes,
    rejected_slot, confirmed_slot, SLOT_SHORT,
)

app = FastAPI(title="本地知识库Agent")

print(f"加载向量模型 {EMBED_MODEL} ...")
embedder = SentenceTransformer(EMBED_MODEL)
print("加载向量库 ...")
chroma = chromadb.PersistentClient(path=CHROMA_DIR)
collection = chroma.get_collection(COLLECTION_NAME)
print(f"知识库就绪，共 {collection.count()} 条")
llm = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": collection.count()}


class AskReq(BaseModel):
    question: str = Field(description="用户的问题")
    user: str = Field(default="anonymous", description="用户标识（可不填）")


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>知识库问答测试</title>
<style>
body{font-family:"Microsoft YaHei",sans-serif;max-width:760px;margin:40px auto;padding:0 16px;background:#f5f6f8;color:#222}
h1{font-size:22px}
.card{background:#fff;border-radius:10px;padding:20px;box-shadow:0 1px 4px rgba(0,0,0,.08)}
textarea{width:100%;height:80px;font-size:15px;padding:10px;border:1px solid #ccc;border-radius:6px;box-sizing:border-box;font-family:inherit}
button{margin-top:12px;padding:10px 28px;font-size:15px;background:#2b6fff;color:#fff;border:0;border-radius:6px;cursor:pointer}
button:hover{background:#1a56d6}
#answer{margin-top:18px;white-space:pre-wrap;line-height:1.7;background:#f0f6ff;border-left:4px solid #2b6fff;padding:14px;border-radius:6px;min-height:40px}
#meta{margin-top:10px;font-size:13px;color:#888}
.err{border-left-color:#e5484d!important;background:#fff0f0!important}
</style>
</head>
<body>
<h1>📚 知识库问答测试</h1>
<div class="card">
<textarea id="q" placeholder="请输入问题，例如：公司招聘流程是怎样的"></textarea>
<button onclick="ask()">提 问</button>
<div id="answer">回答会显示在这里</div>
<div id="meta"></div>
</div>
<script>
async function ask(){
  const q=document.getElementById('q').value.trim();
  const a=document.getElementById('answer'), m=document.getElementById('meta');
  if(!q){alert('请先输入问题');return}
  a.className=''; a.textContent='思考中，请稍候…'; m.textContent='';
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:q,user:'web-test'})});
    const d=await r.json();
    a.textContent=d.answer||JSON.stringify(d);
    if(d.hits&&d.hits.length){
      m.textContent='召回 '+d.hits.length+' 条｜最高相似度：'+d.hits[0].score+'｜来源：'+d.hits[0].source;
    }
  }catch(e){a.className='err'; a.textContent='请求失败：'+e.message}
}
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, summary="中文测试页面")
def index():
    return INDEX_HTML


# ===== 主题兜底：问题主题明确时，把对应文档的块补进候选（向量分不够也不放过）=====
# 这套文档就三篇，按主题路由比死抠阈值稳；多篇文档也只需往这里加一行
FILE_TOPICS = {
    "岗位信息": ("职位", "岗位", "职责", "工作内容", "做什么", "干什么", "任职", "要求",
                 "条件", "资格", "能力", "技能", "经验", "学历", "专业", "光模块",
                 "硬件", "原理图", "PCB", "示波器", "万用表"),
    "岗位薪酬": ("薪", "工资", "待遇", "福利", "社保", "五险", "公积金", "试用期", "体检", "奖金", "涨薪"),
    "公司信息": ("公司", "企业", "上市", "规模", "客户", "业务", "环境", "班车", "办公"),
}
TOPIC_FLOOR = 0.40        # 主题兜底的最低相似度，低于这个就不硬塞


def _topic_files(question: str) -> set:
    """问题命中了哪几个文档主题"""
    return {p for p, kws in FILE_TOPICS.items() if any(k in question for k in kws)}


# 同一份文档最多占几个名额：长文档（如《薪酬福利》8 块）会把名额占满，
# 导致《岗位信息》里"薪资范围：8-12K"这种关键块被挤出去，模型只能照"后续沟通"答
MAX_PER_SOURCE = 4


def _pick_diverse(pool: list, k: int, per_source: int) -> list:
    """按排序依次取块，同一来源最多 per_source 块，保证不同文档都能露脸"""
    picked, used = [], {}
    for c in pool:
        n = used.get(c["source"], 0)
        if n >= per_source:
            continue
        picked.append(c)
        used[c["source"]] = n + 1
        if len(picked) >= k:
            break
    return picked


def retrieve(question: str):
    """向量检索 + 主题兜底，返回命中的分块列表；空列表=没找到"""
    q_vec = embedder.encode([question]).tolist()
    res = collection.query(query_embeddings=q_vec, n_results=max(TOP_K * 2, 12))
    cands = [
        {"text": doc, "score": 1 - dist, "source": meta.get("source", "")}
        # chroma cosine distance = 1 - 相似度；越小越相似
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]
    floor = 1 - SCORE_THRESHOLD          # SCORE_THRESHOLD 是距离上限
    hits = [c for c in cands if c["score"] >= floor]

    # 主题兜底：每篇相关文档补它自己分数最高的两块（只补一块容易漏掉"职责要求"这种长块）
    topics = _topic_files(question)
    for f in topics:
        pool = sorted(
            [c for c in cands if c["source"].startswith(f) and c["score"] >= TOPIC_FLOOR],
            key=lambda c: c["score"], reverse=True,
        )[:2]
        for best in pool:
            if best not in hits:
                print(f"[retrieve] 主题兜底补入 {best['source']}（{best['score']:.3f}）")
                hits.append(best)

    # 主题文档的块加权排序：《薪酬福利》这种长块分数虚高，会把职责块挤到后面
    def rank(c):
        bonus = 0.12 if any(c["source"].startswith(f) for f in topics) else 0.0
        return c["score"] + bonus

    hits.sort(key=rank, reverse=True)

    # 单文档限额：避免一份长文档把名额全占满，其他文档的关键块（如薪资范围）被挤掉
    picked = _pick_diverse(hits, TOP_K, MAX_PER_SOURCE)
    if len(picked) < min(3, len(hits)):        # 知识库只有一篇文档时别把自己限死
        picked += [c for c in hits if c not in picked][: TOP_K - len(picked)]

    return [
        {"text": c["text"], "score": round(c["score"], 4), "source": c["source"]}
        for c in picked
    ]


# ===== 意图识别正则 =====
# 板块0 在招确认（候选人问岗位是否还招）
RE_ZHAO = re.compile(r"还在招|在招吗|招不招|是否在招|还要人|要人吗|招人吗|招聘吗|岗位还在")
# 创作类请求（HR要成稿：JD/话术/消息等）
RE_CREATE = re.compile(
    r"(帮我)?(写|生成|拟|来一?份|出一版|润色|修改).{0,8}"
    r"(JD|话术|职位描述|岗位描述|文案|消息|回复|邀约|邀请)|话术|邀约|职位描述|岗位描述|\bJD\b",
    re.I,
)

# 应聘者拒绝岗位的表达（命中→固定回复并落表；创作类请求在调用处排除）
RE_REJECT = re.compile(
    r"不考虑|不想考虑了|不去了|不去|不想去|放弃|拒绝|不感兴趣|暂时不考虑|不合适|不面试|算了吧|"
    r"另.*(offer|选择|安排)|已找到|不去了",
    re.I,
)


def mark_candidate(user: str, status: str, message: str = ""):
    """应聘者状态表：存在则更新该人状态，不存在则新增一行（utf-8-sig，Excel可直接打开）"""
    rows = []
    if os.path.exists(CANDIDATE_CSV):
        with open(CANDIDATE_CSV, "r", encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.reader(f) if r]
    header = ["user_id", "状态", "最后消息", "更新时间"]
    if not rows:
        rows = [header]
    elif rows[0] != header:
        rows = [header] + rows[1:]
    body = {r[0]: r for r in rows[1:]}
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    body[user] = [user, status, message[:100], now]
    with open(CANDIDATE_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(body.values())


# ===== 会话记忆（按用户隔离，服务重启清空） =====
SESSIONS: dict = {}
MEM_TURNS = 20          # 每人保留最近20条消息（10轮），避免追问记录滚出窗口

# ===== 已追问槽位（超出历史窗口也能记住"问过什么"）=====
ASKED: dict = {}


def _asked_of(user: str, history: list) -> set:
    """合并两份证据：长期记录 + 历史消息里说过的追问"""
    return set(ASKED.get(user, set())) | asked_slots_from_history(history)


def _remember_asked(user: str, answer: str):
    """把本轮回复里出现过的追问记下来，下一轮不许再问"""
    slots = question_slots(answer)
    if slots:
        ASKED.setdefault(user, set()).update(slots)


def _remember(user: str, question: str, answer: str):
    hist = SESSIONS.setdefault(user, [])
    hist.append({"role": "user", "content": question})
    hist.append({"role": "assistant", "content": answer})
    SESSIONS[user] = hist[-MEM_TURNS:]
    _remember_asked(user, answer)


def _kb_context(hits: list) -> str:
    return "\n\n".join(f"[来源: {h['source']}] {h['text']}" for h in hits)


_WEEK = "一二三四五六日"


def _now_note() -> str:
    """给模型一个确定的"今天"：星期由代码算好，不让模型自己推（推错一位很常见）"""
    now = datetime.datetime.now()
    return f"{now.year}年{now.month}月{now.day}日 星期{_WEEK[now.weekday()]}"


def _advisor_answer(question: str, history: list, hits: list = None, asked: set = None) -> str:
    """创作模式：五大板块成稿，携带会话记忆；有知识库命中时附上供引用"""
    system = ADVISOR_SYSTEM_PROMPT
    # 时间放在末尾：前缀不变，DeepSeek 的上下文缓存还能命中
    system += "\n\n# 当前时间\n" + _now_note()
    if asked:
        system += "\n# 已经问过的内容（禁止再问，也不许换个说法再问一遍）\n" + prompt_notes(asked)
    if hits:
        system += "\n# 可引用的知识库内容（成稿涉及岗位、薪酬、公司信息时优先使用以下事实）\n" + _kb_context(hits)
    messages = [{"role": "system", "content": system}]
    messages += history
    messages.append({"role": "user", "content": question})
    resp = llm.chat.completions.create(
        model=DEEPSEEK_MODEL, messages=messages,
        temperature=TEMPERATURE, stream=False,
    )
    return resp.choices[0].message.content


@app.post("/ask", summary="提问（意图分流：顾问成稿 / 知识库问答）",
          description="传入问题和用户标识，返回回答、召回分块及模式")
def ask(req: AskReq):
    question = req.question.strip()
    if not question:
        return {"answer": REPLY_EMPTY, "hits": [], "mode": "empty"}

    user = (req.user or "anonymous").strip() or "anonymous"
    history = list(SESSIONS.get(user, []))

    # 0) 应聘者拒绝岗位：固定回复 + 写入状态表（创作类请求除外）
    if RE_REJECT.search(question) and not RE_CREATE.search(question):
        mark_candidate(user, "拒绝", question)
        _remember(user, question, REPLY_REJECT)
        return {"answer": REPLY_REJECT, "hits": [], "mode": "reject"}

    # 0.5) 条件不接受（加班/出差/通勤谈不拢）：礼貌收尾 + 落表，留后续岗位的口子
    slot = rejected_slot(question, history)
    if slot:
        mark_candidate(user, "条件不符", f"{question}（{SLOT_SHORT[slot]}）")
        _remember(user, question, REPLY_NOT_MATCH)
        return {"answer": REPLY_NOT_MATCH, "hits": [], "mode": "not_match"}

    # 0.6) 条件确认（对方接受加班/出差）：记一笔，方便后续筛人；回复仍走正常流程
    confirmed = confirmed_slot(question, history)
    if confirmed == "overtime":
        mark_candidate(user, "已确认条件", f"{question}（接受{SLOT_SHORT[confirmed]}）")

    asked = _asked_of(user, history)     # 本轮开始前，已经问过哪些
    hits = retrieve(question)

    def finish(answer: str, mode: str):
        """统一出口护栏：剥掉重复追问，删空了就给一句自然过渡"""
        cleaned, removed = strip_repeats(answer, asked)
        if removed:
            print(f"[followup] 剥离重复追问 -> {cleaned!r}")
        final = cleaned or REPLY_NO_REPEAT
        _remember(user, question, final)
        return {"answer": final, "hits": hits, "mode": mode}

    # 1) 在招确认 / 创作请求 → 顾问模式（知识库命中时附带供引用）
    if RE_ZHAO.search(question) or RE_CREATE.search(question):
        return finish(_advisor_answer(question, history, hits, asked), "advisor")

    # 2) 知识库优先：制度/薪酬/岗位/公司信息（带上下文，避免重复解释同一件事）
    if hits:
        prompt = SYSTEM_PROMPT.format(
            context=_kb_context(hits), question=question, now=_now_note()
        )
        resp = llm.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=history + [{"role": "user", "content": prompt}],
            temperature=TEMPERATURE,
            stream=False,
        )
        return finish(resp.choices[0].message.content, "kb")

    # 3) 检索为空：有上下文 → 顾问续聊；没有 → 四选一引导
    if history:
        return finish(_advisor_answer(question, history, None, asked), "advisor")

    return {"answer": REPLY_FALLBACK, "hits": [], "mode": "fallback"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
