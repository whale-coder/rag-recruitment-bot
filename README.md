# RAG-recruitment-robert

基于本地 RAG 知识库的钉钉招聘智能问答机器人。

系统将公司介绍、岗位职责、薪酬福利等文档进行分块与向量化后存入本地向量数据库，在收到用户提问时通过语义检索召回相关片段，再交由大模型结合上下文生成准确回答；同时具备意图识别能力，可自动区分知识库问答、JD 与话术创作等不同场景，并对候选人的拒绝表达、条件不接受等信号进行识别与状态记录。机器人通过钉钉长连接接入，支持按用户隔离的会话记忆与追问去重护栏，整体形成「文档入库 → 语义检索 → 大模型生成 → 钉钉触达 → 候选人状态沉淀」的招聘沟通闭环，可替代人工重复回答岗位与公司相关问题，提升招聘沟通效率。

## 功能特性

- **本地知识库问答**：PDF / TXT / MD 文档 → 分块 → 向量化 → ChromaDB 检索，回答有原文依据，不编造
- **意图分流**：知识库问答 / JD 与话术创作 / 拒绝识别 / 条件不接受收尾，各走各的处理逻辑
- **检索优化**：主题兜底（关键词命中强制补块）、单文档限额（防长文档挤掉关键块）、相似度阈值过滤
- **会话记忆**：按用户隔离，保留最近 10 轮上下文
- **追问护栏**：识别已经问过的槽位并剥离，避免 AI 反复追问同一件事
- **候选人状态落表**：拒绝、条件不符、已确认条件等状态写入 CSV，Excel 可直接打开
- **钉钉接入**：Stream 长连接，实时收发单聊消息
- **容器化**：提供 Dockerfile 与 docker-compose

## 系统架构

```
钉钉用户发消息
     │
     ▼
send_robot_agent.py        钉钉长连接网关（收消息、回消息）
     │  POST /ask {question, user}
     ▼
agent_server.py            本地 FastAPI 服务（端口 8000）
     │
     ├── 语义检索 ──────►  ChromaDB 向量库
     │                          ▲
     │                          │ ingest.py（分块 + 向量化）
     │                     文档 pdf / txt / md
     ▼
DeepSeek（OpenAI 兼容接口）生成回答
     │
     ▼
candidates.csv（候选人状态记录）
```

## 快速开始

### 环境要求

- Python 3.10+
- 可访问的 DeepSeek API（或任意 OpenAI 兼容接口）
- 可选：钉钉企业应用（用于接入机器人）

### 安装

```bash
git clone https://github.com/whale-coder/RAG-recruitment-robert.git
cd RAG-recruitment-robert
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 配置

```bash
copy kb_config.example.py kb_config.py
```

编辑 `kb_config.py`，填入你自己的密钥与机器人凭证：

| 配置项 | 说明 |
|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek API 密钥（https://platform.deepseek.com） |
| `DING_CLIENT_ID` / `DING_CLIENT_SECRET` / `DING_ROBOT_CODE` | 钉钉应用凭证（https://open-dev.dingtalk.com） |

> `kb_config.py` 已被 `.gitignore` 忽略，不会被提交。

### 入库知识库

把你的文档（pdf / txt / md）放到某个目录，然后：

```bash
python ingest.py "你的文档目录"
```

每次运行为**全量重建**，请一次性列出所有要入库的文件。首次运行会自动下载约 100MB 的中文向量模型。

### 启动问答服务

```bash
python -m uvicorn agent_server:app --host 127.0.0.1 --port 8000
```

浏览器打开 http://127.0.0.1:8000 可看到中文测试页面，直接提问验证效果。

健康检查：

```bash
curl http://127.0.0.1:8000/health
```

### 接入钉钉

```bash
python send_robot_agent.py
```

凭证已配置在 `kb_config.py` 中，也可用命令行参数覆盖：

```bash
python send_robot_agent.py --client_id="xxx" --client_secret="xxx" --robot_code="xxx"
```

### Docker 部署

```bash
docker compose up -d
```

## 项目结构

```
.
├── agent_server.py                 # 核心：FastAPI 问答服务（检索 + 意图分流 + 会话记忆）
├── ingest.py                       # 文档入库：分块 → 向量化 → 重建向量库
├── followup_guard.py               # 追问护栏：识别并剥离重复追问
├── send_robot_agent.py             # 钉钉机器人网关（接入问答服务）
├── send_robot_private_message.py   # 钉钉机器人直连版（不走知识库，备用）
├── kb_config.example.py            # 配置模板（复制为 kb_config.py 使用）
├── requirements.txt
├── Dockerfile / docker-compose.yml
└── .gitignore
```

## 配置说明

| 环境变量 / 配置项 | 默认值 | 说明 |
|---|---|---|
| `EMBED_MODEL` | `BAAI/bge-small-zh-v1.5` | 中文向量模型 |
| `CHROMA_DIR` | `./chroma_kb` | 向量库目录 |
| `TOP_K` | `8` | 检索条数 |
| `SCORE_THRESHOLD` | `0.50` | 相似度下限（余弦距离上限） |
| `TEMPERATURE` | `0.1` | 越低越不容易编造 |
| `AGENT_HOST` / `AGENT_PORT` | `127.0.0.1` / `8000` | 问答服务监听地址 |

## License

[MIT](LICENSE)
