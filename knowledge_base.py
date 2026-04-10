import streamlit as st
from typing import List, Dict, Any
from session_helper import get_redis_client
from milvus_helper import (
    create_or_reset_collection,
    compute_embeddings_for_chunks,
    insert_data,
    BgeModel
)
from split_helper import split_vehicle_manual
from config import BGE_URL
# 假定Document定义（根据split_vehicle_manual返回结构）
class Document:
    def __init__(self, page_content: str, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}

redis_client = get_redis_client()

# 下拉框选择存在的知识库
def knowledge_choice():
    existing_collections = redis_client.smembers("knowledge_collections")
    if existing_collections:
        # 检查existing_collections里每个元素，如果是bytes，则解码为str
        existing_collections = [c.decode() if isinstance(c, bytes) else c for c in existing_collections]
        options = ["AI自动选择知识库"] + existing_collections
    else:
        options = ["暂无已创建知识库"]
    target_collection = st.selectbox("选择要大模型参考的知识库", options=options, index=0)

    return target_collection

def knowledge_base():
    st.set_page_config(page_title="知识库管理与文档上传", layout="wide")
    st.title("知识库管理与Markdown文档上传切分工具")

    # --- 显示已有知识库（放在页面主区域顶部） ---
    st.header("当前已创建的知识库")

    existing_collections = redis_client.smembers("knowledge_collections")  # 用集合存储
    if existing_collections:
        existing_collections = [c.decode() if isinstance(c, bytes) else c for c in existing_collections]

        # 为每个知识库添加删除按钮
        for col in existing_collections:
            col_col1, col_col2 = st.columns([4, 1])
            with col_col1:
                st.write(f"- {col}")
            with col_col2:
                if st.button(f"🗑️ 删除", key=f"delete_{col}", use_container_width=True):
                    # 使用 session_state 标记要删除的知识库
                    st.session_state[f"confirm_delete_{col}"] = True
                    st.rerun()

            # 显示确认删除对话框
            if st.session_state.get(f"confirm_delete_{col}", False):
                with st.expander(f"⚠️ 确认删除知识库 '{col}'", expanded=True):
                    st.warning(f"此操作将永久删除知识库 '{col}' 及其所有数据，无法恢复！")

                    confirm_col1, confirm_col2 = st.columns(2)
                    with confirm_col1:
                        if st.button("✅ 确认删除", key=f"confirm_del_{col}", type="primary", use_container_width=True):
                            try:
                                # 从 Milvus 删除集合
                                from milvus_helper import client
                                client.drop_collection(col)

                                # 从 Redis 中移除
                                redis_client.srem("knowledge_collections", col)

                                # 清除确认状态
                                st.session_state[f"confirm_delete_{col}"] = False

                                st.success(f"✅ 知识库 '{col}' 已成功删除！")
                                st.rerun()
                            except Exception as e:
                                st.error(f"❌ 删除知识库失败: {e}")
                    with confirm_col2:
                        if st.button("❌ 取消", key=f"cancel_del_{col}", use_container_width=True):
                            st.session_state[f"confirm_delete_{col}"] = False
                            st.rerun()
    else:
        st.write("暂无已创建知识库")

    st.markdown("---")

    # --- 1. 创建/重置知识库表单 ---
    st.header("步骤1：创建或重置知识库")
    with st.form("collection_form"):
        collection_name = st.text_input("请输入知识库名称", max_chars=50)
        submit_collection = st.form_submit_button("创建/重置知识库")

    if submit_collection:
        if not collection_name.strip():
            st.error("知识库名称不能为空！")
        else:
            try:
                create_or_reset_collection(collection_name.strip())
                redis_client.sadd("knowledge_collections", collection_name.strip())
                st.success(f"知识库 '{collection_name.strip()}' 创建/重置成功。已保存到Redis。")
                st.rerun()
            except Exception as e:
                st.error(f"创建知识库失败: {e}")

    st.markdown("---")
    st.header("步骤2：上传Markdown文档切分并存入知识库")

    # 3. 上传Markdown文档
    uploaded_file = st.file_uploader("上传Markdown文件 (*.md)", type=["md"])

    if uploaded_file is not None:
        try:
            # 读取文本
            raw_md = uploaded_file.read().decode("utf-8")
            # 切分文档
            chunks: List[Document] = split_vehicle_manual(raw_md)
            st.write(f"文档已切分成 **{len(chunks)}** 个片段。")

            # 选择存入哪个知识库
            if existing_collections:
                options = ["请选择知识库"] + existing_collections
                target_collection = st.selectbox("选择要存储的知识库", options=options, index=0)
                if target_collection == "请选择知识库":
                    st.warning("请先选择一个有效的知识库")
                    target_collection = None
            else:
                st.warning("请先创建知识库后再上传文档")
                target_collection = None

            if target_collection:
                # 文档编号管理（可用redis计数器，避免编号重复）
                doc_num_key = f"{target_collection}_doc_num"
                doc_idx = redis_client.incr(doc_num_key)
                doc_id = f"doc_{doc_idx:03d}"
                st.info(f"分配文档编号: {doc_id}")

                # # 切分文档
                # chunks: List[Document] = split_vehicle_manual(raw_md)
                # st.write(f"文档已切分成 **{len(chunks)}** 个片段。")

                # 嵌入向量计算
                with st.spinner("计算文档片段向量..."):
                    bge_model = BgeModel(BGE_URL)
                    embedding_chunks: List[Dict[str, Any]] = compute_embeddings_for_chunks(chunks, bge_model)

                st.success("向量计算完成。")

                # 入库
                with st.spinner("写入Milvus知识库中..."):
                    insert_data(embedding_chunks, doc_id=doc_id, collection_name=target_collection)

                st.success(f"文档片段成功写入知识库：{target_collection}。")

            # 展示拆分片段摘要：
            st.markdown("### 文档切分片段预览：")
            for i, chunk in enumerate(chunks, start=1):
                preview_text = chunk.page_content[:120].replace("\n", " ")
                st.markdown(f"- **片段 {i}：** {preview_text}...")

        except Exception as e:
            st.error(f"处理上传文档出错：{e}")

if __name__ == "__main__":
    knowledge_base()
