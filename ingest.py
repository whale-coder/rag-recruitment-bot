# -*- coding: utf-8 -*-
r"""
文档入库脚本：多文档 → 分块 → 向量化 → 重建 ChromaDB 向量库
用法（三种任选）：
  python ingest.py "文件1.pdf" "文件2.pdf" ...          # 指定多个文件
  python ingest.py "D:\我的资料"                         # 整个文件夹（取其中 pdf/txt/md）
  python ingest.py "D:\我的资料\*.pdf"                   # 通配符
说明：每次运行为全量重建（清空旧库），所以要把要入库的文件一次性全部列出。
"""
import sys
import os
import glob
import re
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

from kb_config import EMBED_MODEL, CHROMA_DIR, COLLECTION_NAME

SUPPORTED_EXT = {".pdf", ".txt", ".md"}
MIN_CHARS = 50          # 单文件可提取文字的下限，低于视为扫描版/空文件，跳过


def collect_files(args: list) -> list:
    """把命令行参数展开成具体文件列表（支持文件/目录/通配符）"""
    files = []
    for a in args:
        if os.path.isdir(a):                       # 目录 → 里面所有支持的文件
            for ext in SUPPORTED_EXT:
                files.extend(glob.glob(os.path.join(a, f"*{ext}")))
        elif any(ch in a for ch in "*?"):           # 通配符
            files.extend(glob.glob(a))
        else:                                       # 普通文件
            files.append(a)
    # 去重、排序、过滤存在的文件
    seen, result = set(), []
    for f in files:
        f = os.path.abspath(f)
        if f not in seen and os.path.isfile(f):
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXT:
                seen.add(f)
                result.append(f)
    return result


def load_file(path: str) -> str:
    """读取单个文件的文字（pdf/txt/md）"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(path)
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    # 清洗：压缩多余空白
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_chunks(text: str, max_len: int = 500, overlap: int = 50) -> list:
    """按空行分段，超长段落再按句子硬切，相邻块保留重叠"""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    for para in paragraphs:
        if len(para) <= max_len:
            chunks.append(para)
            continue
        sentences = re.split(r"(?<=[。！？；])", para)
        buf = ""
        for s in sentences:
            if len(buf) + len(s) > max_len and buf:
                chunks.append(buf)
                buf = buf[-overlap:] + s
            else:
                buf += s
        if buf.strip():
            chunks.append(buf)
    # 过滤太短的碎片（如页码、标点）
    return [c for c in chunks if len(c) >= 10]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    files = collect_files(sys.argv[1:])
    if not files:
        print("!! 没有找到任何可处理的文件（支持 pdf/txt/md）")
        sys.exit(1)

    # ===== 逐文件读取 + 分块 =====
    all_chunks, all_metas = [], []
    print(f"共发现 {len(files)} 个文件\n")
    for i, f in enumerate(files, 1):
        name = os.path.basename(f)
        try:
            text = load_file(f)
        except Exception as e:
            print(f"[{i}] {name} -> 读取失败，跳过：{e}")
            continue
        if len(text) < MIN_CHARS:
            print(f"[{i}] {name} -> 可提取文字仅 {len(text)} 字符（疑似扫描版/图片PDF），跳过")
            continue
        chunks = split_chunks(text)
        print(f"[{i}] {name} -> {len(text)} 字符，切成 {len(chunks)} 块")
        all_chunks.extend(chunks)
        all_metas.extend([{"source": name, "idx": j} for j in range(len(chunks))])

    if not all_chunks:
        print("\n!! 所有文件都没有产出有效分块，入库终止")
        sys.exit(1)

    # ===== 向量化（一次完成）=====
    print(f"\n合计 {len(all_chunks)} 个分块，加载向量模型 {EMBED_MODEL}（首次运行需下载约100MB）")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(all_chunks, show_progress_bar=True, batch_size=32)
    print("向量化完成")

    # ===== 重建向量库（只清空一次，全部写入）=====
    print(f"写入向量库 {CHROMA_DIR}")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    col = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[f"chunk_{i}" for i in range(len(all_chunks))],
        embeddings=embeddings.tolist(),
        documents=all_chunks,
        metadatas=all_metas,
    )
    print(f"\n完成！知识库已重建：{CHROMA_DIR}\\  共 {len(all_chunks)} 条（来自 {len(files)} 个文件）")
    print("下一步：重启问答服务  python -m uvicorn agent_server:app --host 127.0.0.1 --port 8000")


if __name__ == "__main__":
    main()
