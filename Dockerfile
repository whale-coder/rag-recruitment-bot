# ① 基础镜像：Python 3.10（服务器本地已有镜像，免下载免登录）
FROM docker.xuanyuan.run/library/python:3.10.19-trixie

# ② 环境变量
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    TZ=Asia/Shanghai

# ③ 工作目录
WORKDIR /app

# ④ 先装依赖（放代码前面：改代码重建时复用本层缓存，不用重装）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# ⑤ 再拷业务代码（只拷运行必需的）
COPY agent_server.py send_robot_agent.py ingest.py kb_config.py followup_guard.py ./
COPY kb_docs ./kb_docs

# ⑥ 声明端口（文档作用，真正映射在 compose 里做）
EXPOSE 8000

# ⑦ 启动命令：问答服务（0.0.0.0 = 容器外才能访问）
CMD ["python", "-m", "uvicorn", "agent_server:app", "--host", "0.0.0.0", "--port", "8000"]
