# !/usr/bin/env python
# -*- coding: utf-8 -*-
"""
钉钉机器人接入本地 Agent 服务（原版 send_robot_private_message.py 的改造版）
用法与原版相同：
python send_robot_agent.py --client_id="xxx" --client_secret="xxx" --robot_code="xxx"
"""
import argparse
import logging
import requests

from dingtalk_stream import AckMessage
import dingtalk_stream
from alibabacloud_dingtalk.oauth2_1_0.client import Client as dingtalkoauth2_1_0Client
from alibabacloud_tea_openapi import models as open_api_models
from alibabacloud_dingtalk.oauth2_1_0 import models as dingtalkoauth_2__1__0_models
from alibabacloud_dingtalk.robot_1_0.client import Client as dingtalkrobot_1_0Client
from alibabacloud_dingtalk.robot_1_0 import models as dingtalkrobot__1__0_models
from alibabacloud_tea_util import models as util_models
import time

from kb_config import AGENT_URL, DING_CLIENT_ID, DING_CLIENT_SECRET, DING_ROBOT_CODE

_token_cache = {"token": None, "expire": 0}


def setup_logger():
    logger = logging.getLogger()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        '%(asctime)s %(name)-8s %(levelname)-8s %(message)s [%(filename)s:%(lineno)d]'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def define_options():
    parser = argparse.ArgumentParser()
    # 凭证默认从 kb_config.py 读取，也可用命令行参数覆盖
    parser.add_argument('--client_id', dest='client_id', default=DING_CLIENT_ID)
    parser.add_argument('--client_secret', dest='client_secret', default=DING_CLIENT_SECRET)
    parser.add_argument('--robot_code', dest='robot_code', default=DING_ROBOT_CODE)
    return parser.parse_args()


def get_token(options):
    """获取 access_token，带本地缓存（2小时有效，提前200秒刷新）"""
    now = time.time()
    if _token_cache["token"] and now < _token_cache["expire"]:
        return _token_cache["token"]
    config = open_api_models.Config()
    config.protocol = 'https'
    config.region_id = 'central'
    client = dingtalkoauth2_1_0Client(config)
    req = dingtalkoauth_2__1__0_models.GetAccessTokenRequest(
        app_key=options.client_id, app_secret=options.client_secret)
    try:
        response = client.get_access_token(req)
        token = getattr(response.body, "access_token", None)
        expire_in = getattr(response.body, "expire_in", 7200)
        if token:
            _token_cache["token"] = token
            _token_cache["expire"] = now + expire_in - 200
        return token
    except Exception as err:
        print(f"获取token失败: {err}")
        return None


def send_text(access_token: str, options, user_ids: list, content: str):
    """向用户发送文本消息"""
    config = open_api_models.Config()
    config.protocol = 'https'
    config.region_id = 'central'
    client = dingtalkrobot_1_0Client(config)
    headers = dingtalkrobot__1__0_models.BatchSendOTOHeaders()
    headers.x_acs_dingtalk_access_token = access_token
    req = dingtalkrobot__1__0_models.BatchSendOTORequest(
        robot_code=options.robot_code,
        user_ids=user_ids,
        msg_key='sampleText',
        msg_param='{"content":%s}' % _json_str(content),
    )
    try:
        response = client.batch_send_otowith_options(
            req, headers, util_models.RuntimeOptions())
        print("单聊消息发送成功，返回：", response)
        return response
    except Exception as err:
        print("发送单聊消息失败：", err)
        return None


def _json_str(s: str) -> str:
    """把字符串安全地转成 JSON 字符串字面量（处理引号换行）"""
    import json
    return json.dumps(s, ensure_ascii=False)


def ask_agent(question: str, user_id: str = "anonymous") -> str:
    """调用本地 Agent 服务获取回答（user_id 用于按人隔离会话记忆）"""
    try:
        resp = requests.post(
            AGENT_URL,
            json={"question": question, "user": user_id or "anonymous"},
            timeout=120,
        )
        data = resp.json()
        return data.get("answer", "服务返回异常，请稍后再试")
    except Exception as e:
        # 服务没启动等兜底
        return f"问答服务暂不可用（{e}），请确认 agent_server 是否已启动。"


class AgentHandler(dingtalk_stream.ChatbotHandler):
    """收到钉钉消息 → 问本地Agent → 回复"""

    def __init__(self, logger: logging.Logger = None, options=None):
        super(dingtalk_stream.ChatbotHandler, self).__init__()
        self.logger = logger
        self.options = options

    async def process(self, callback: dingtalk_stream.CallbackMessage):
        incoming_message = dingtalk_stream.ChatbotMessage.from_dict(callback.data)
        user_id = incoming_message.sender_staff_id

        # 提取用户发来的文字
        question = ""
        try:
            question = (incoming_message.text.content or "").strip()
        except Exception:
            pass
        if not question:
            question = ""

        if self.logger:
            self.logger.info(f"收到用户消息: {question!r}")

        answer = ask_agent(question, user_id) if question else "请发送文字形式的问题哦～"

        # 消息过长时截断（钉钉单条文本有长度限制）
        if len(answer) > 4000:
            answer = answer[:4000] + "\n……（内容过长已截断）"

        access_token = get_token(self.options)
        if access_token:
            send_text(access_token, self.options, [user_id], answer)
        else:
            if self.logger:
                self.logger.error("access_token 获取失败")
        return AckMessage.STATUS_OK, 'OK'


def main():
    logger = setup_logger()
    options = define_options()
    credential = dingtalk_stream.Credential(options.client_id, options.client_secret)
    client = dingtalk_stream.DingTalkStreamClient(credential)
    client.register_callback_handler(
        dingtalk_stream.chatbot.ChatbotMessage.TOPIC,
        AgentHandler(logger, options))
    logger.info("钉钉机器人已启动，等待消息...")
    client.start_forever()


if __name__ == "__main__":
    main()
