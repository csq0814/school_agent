import re
from typing import List
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def custom_post_process_short_warnings_and_titles(
    chunks: List[Document],
    min_meaningful_length: int = 60,   # 低于这个认为是“几乎没内容”
) -> List[Document]:
    result = []
    pending_title = None

    for chunk in chunks:
        content = chunk.page_content.strip()
        length = len(content)

        # 只剩标题或极短内容（比如只有 # xxx...）
        if length < min_meaningful_length and (
            content.startswith('#') or
            any(kw in content[:30] for kw in ("注意！", "警告！", "说明！"))
        ):
            if pending_title:
                # 上一个标题也没内容，丢弃或合并，这里简单丢弃旧的
                pass
            pending_title = chunk  # 暂存这个标题，等待下一个有内容的块
            continue

        # 有实质内容了
        if pending_title:
            # 把前面暂存的标题合并进来
            combined = pending_title.page_content.rstrip() + "\n\n" + content
            new_doc = Document(
                page_content=combined,
                metadata={**pending_title.metadata, **chunk.metadata}
            )
            result.append(new_doc)
            pending_title = None
        else:
            result.append(chunk)

    return result


def split_vehicle_manual(document_text: str) -> List[Document]:
    """
    三级拆分流程， + bge-m3
    """
    # ── 第一级：按标题 + 常见警示块切割 ────────────────────────────────
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False  # 保留标题本身，便于后续理解
    )

    level1_docs = md_splitter.split_text(document_text)

    # ── 第二级：对过长的块再做递归切分 ─────────────────────────────────
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=320,  # bge-m3 在 300~400 token 范围表现较好
        chunk_overlap=80,
        length_function=len,
        # 中文分隔符优先级（尽量按自然语句断开）
        separators=[
            "\n\n", "\n",
            "。", "！", "？", "；",
            "，", "、", " ", "",
        ],
        keep_separator=True,  # 保留分隔符，避免句子被截断得太生硬
        add_start_index=True,  # 可选：方便后续溯源
    )

    level2_docs = []
    for doc in level1_docs:
        if len(doc.page_content) > 600:
            sub_chunks = recursive_splitter.split_documents([doc])
            level2_docs.extend(sub_chunks)
        else:
            level2_docs.append(doc)

    # ── 第三级：后处理短警示块合并 ─────────────────────────────────────
    # final_chunks = custom_post_process_short_warnings_and_titles(level2_docs, min_meaningful_length=60)
    final_chunks = level2_docs

    return final_chunks

# ── 使用示例 ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    with open("school_helper_agent\docs\查询数据库.md", encoding="utf-8") as f:
        raw_text = f.read()
        

    chunks = split_vehicle_manual(raw_text)

    print(f"最终得到 {len(chunks)} 个 chunk")
    for i, c in enumerate(chunks[:], 1):
        print(f"Chunk {i:2d} | {len(c.page_content):4d} 字 | meta: {c.metadata}")
        print(c.page_content[:].replace("\n", " ").strip())
        print("-" * 160)