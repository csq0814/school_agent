from pymilvus import MilvusClient, DataType, AnnSearchRequest, RRFRanker
import numpy as np
import requests
import base64
import pickle
import os
import typing as t
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from typing import List, Dict, Any
from pathlib import Path
from config import (
    MILVUS_URI,
    EMBEDDING_CONFIG,
    BGE_URL
)
# ==================== Milvus 初始化（全局单例） ====================
# MILVUS_URI = os.getenv("MILVUS_URI") # 你的 Milvus 地址
COLLECTION_NAME1 = "school_information"
COLLECTION_NAME2 = "student_affairs"
COLLECTION_NAME3 = "course_administration"
API_BASE_URL = EMBEDDING_CONFIG["api_base_url"]
MODEL_NAME = EMBEDDING_CONFIG["model_name"]                     # 模型名
API_KEY = EMBEDDING_CONFIG["api_key"]                      # 接口密钥
REQUEST_TIMEOUT = EMBEDDING_CONFIG["request_timeout"]                           # 超时时间

client = MilvusClient(uri=MILVUS_URI)
print("Milvus 连接成功")

class BgeModel(object):
    def __init__(self, url):
        self.url = url

    def embed(self, text):
        return self._fetch_embedding(text)

    def rerank(self, query: str, contents: t.List[str], top_k: int = 20):
        return self._fetch_rerank(query, contents, top_k)

    def _fetch_embedding(self, text: str):
        url = f"{self.url}/api/emb/embedding"
        r = requests.post(url, json={"content": text}, timeout=REQUEST_TIMEOUT)
        try:
            body = r.json()
        except ValueError:
            r.raise_for_status()
            raise RuntimeError(f"向量化接口返回非 JSON：{r.text[:500]}") from None
        if r.status_code >= 400:
            raise RuntimeError(
                f"向量化接口 HTTP {r.status_code}：{body}"
            )
        if "data" not in body:
            # 常见：URL/路径错误、鉴权失败、服务端返回 error/message/detail 等
            raise RuntimeError(
                f"向量化接口未返回 data 字段（请核对 BGEM3_BASE_URL 与接口文档）。完整响应：{body}"
            )
        data = body["data"]
        dense = base64.b64decode(data['dense'].encode('utf-8'))
        sparse = base64.b64decode(data['sparse'].encode('utf-8'))
        data['dense'] = pickle.loads(dense)
        data['sparse'] = pickle.loads(sparse)
        return data

    def _fetch_rerank(self, query: str, contents: t.List[str], top_k: int = 20):
        url = f"{self.url}/api/emb/rerank"
        response = requests.post(
            url, json={"query": query, "contents": contents, "top_k": top_k}, timeout=REQUEST_TIMEOUT
        )
        print(response.json())
        return response.json()["data"]

def compute_embeddings_for_chunks(
    chunks: list[Document],
    bge_model: BgeModel
) -> list[dict]:
    """
    为所有 chunks 计算 dense 和 sparse embedding
    返回 list[dict]，每个 dict 包含：
    - dense: list[float]
    - sparse: dict[int, float]（Milvus 插入所需格式）
    - content: str
    - metadata: dict
    """
    embeddings_list = []

    for chunk in chunks:
        emb = bge_model.embed(chunk.page_content)

        # 处理 dense（list of list → list[float]）
        dense_raw = emb['dense']
        if isinstance(dense_raw, list) and len(dense_raw) == 1:
            dense = np.array(dense_raw[0]).tolist()  # 转 list[float]
        else:
            dense = np.array(dense_raw).flatten().tolist()

        # sparse 转成 Milvus 要求的 dict[int, float]
        sparse_raw = emb['sparse']
        sparse_dict = {
            int(idx): float(val)
            for idx, val in zip(sparse_raw.indices, sparse_raw.data)
        }

        embeddings_list.append({
            "dense": dense,
            "sparse": sparse_dict,
            "content": chunk.page_content,
            "metadata": chunk.metadata if hasattr(chunk, 'metadata') else {},
            "original_chunk": chunk  # 可选：保留原始 Document
        })

    print(f"已为 {len(chunks)} 个 chunk 计算 embedding")
    return embeddings_list

# ==================== 1. 创建集合（如果不存在） ====================
def create_or_reset_collection(collection_name: str):
    """
    创建或重置集合（带 dense 和 sparse 索引）
    """
    if client.has_collection(collection_name):
        print(f"集合 {collection_name} 已存在，正在删除...")
        client.drop_collection(collection_name)
        print("✓ 旧集合已删除")

    schema = client.create_schema(auto_id=True, enable_dynamic_field=True)

    # 字段定义（与 embedding_helper.py 适配）
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("dense_embedding", DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("content", DataType.VARCHAR, max_length=4096)
    schema.add_field("header_1", DataType.VARCHAR, max_length=500)
    schema.add_field("header_2", DataType.VARCHAR, max_length=500)
    schema.add_field("header_3", DataType.VARCHAR, max_length=500)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=100)
    schema.add_field("chunk_index", DataType.INT64)

    # 索引参数
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="dense_embedding",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200}
    )
    index_params.add_index(
        field_name="sparse_embedding",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP"
    )

    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params
    )

    # 加载集合
    client.load_collection(collection_name)
    print(f"集合 {collection_name} 创建并加载成功")

# ==================== 2. 插入数据 ====================
def insert_data(embeddings_list: List[Dict[str, Any]], doc_id: str, collection_name: str):
    """
    插入或更新数据（先删除旧 doc_id 记录）
    embeddings_list 来自 embedding_helper.py 的 compute_embeddings_for_chunks
    """
    # 删除旧数据
    delete_expr = f"doc_id == '{doc_id}'"
    delete_result = client.delete(
        collection_name=collection_name,
        filter=delete_expr
    )
    if delete_result:
        print(f"已删除 {len(delete_result)} 条旧记录 (doc_id={doc_id})")

    # 准备插入数据
    data = []
    for i, emb_item in enumerate(embeddings_list):
        meta = emb_item["metadata"]
        entity = {
            "dense_embedding": emb_item["dense"],          # list[float]
            "sparse_embedding": emb_item["sparse"],        # dict[int, float]
            "content": emb_item["content"],
            "header_1": meta.get("Header 1", ""),
            "header_2": meta.get("Header 2", ""),
            "header_3": meta.get("Header 3", ""),
            "doc_id": doc_id,
            "chunk_index": i
        }
        data.append(entity)

    insert_result = client.insert(
        collection_name=collection_name,
        data=data
    )
    print(f"插入成功：{len(data)} 条记录 (doc_id={doc_id})")
    return insert_result


# ==================== 3. 混合检索（从 Milvus） ====================
def hybrid_search_from_milvus(
    query: str,
    bge_model: BgeModel,
    top_k: int = 5,
    filter_expr: str = None,
    verbose: bool = True,  # 新增参数，控制是否打印
    collection_name: str = COLLECTION_NAME1,
):
    """
    从 Milvus 执行混合检索（dense + sparse）
    返回 top-k 结果列表
    """
    # 计算 query embedding
    query_emb = bge_model.embed(query)

    # dense
    query_dense_raw = query_emb['dense']
    if isinstance(query_dense_raw, list) and len(query_dense_raw) == 1:
        query_dense = np.array(query_dense_raw[0]).flatten().tolist()
    else:
        query_dense = np.array(query_dense_raw).flatten().tolist()

    # sparse（转 dict[int, float]，兼容 scipy 稀疏与 dict）
    query_sparse_raw = query_emb['sparse']
    if isinstance(query_sparse_raw, dict):
        query_sparse_dict = {int(k): float(v) for k, v in query_sparse_raw.items()}
    else:
        query_sparse_dict = {
            int(idx): float(val)
            for idx, val in zip(query_sparse_raw.indices, query_sparse_raw.data)
        }

    # dense 检索请求
    dense_req = AnnSearchRequest(
        data=[query_dense],
        anns_field="dense_embedding",
        param={"metric_type": "COSINE", "params": {"ef": 128}},
        limit=top_k * 3
    )

    # sparse 检索请求
    sparse_req = AnnSearchRequest(
        data=[query_sparse_dict],
        anns_field="sparse_embedding",
        param={"metric_type": "IP"},
        limit=top_k * 3
    )

    # 修改这里：使用位置参数 + reqs
    results = client.hybrid_search(
        collection_name,  # collection_name (位置1)
        [dense_req, sparse_req],  # reqs (位置2)
        RRFRanker(k=60),  # ranker (位置3)
        limit=top_k,
        filter=filter_expr,
        output_fields=[
            "content", "doc_id", "chunk_index",
            "header_1", "header_2", "header_3"
        ]
    )

    # 格式化输出
    formatted = []
    for hit_group in results:
        for hit in hit_group:
            formatted.append({
                "content": hit["entity"]["content"],
                "doc_id": hit["entity"]["doc_id"],
                "chunk_index": hit["entity"]["chunk_index"],
                "score": hit["distance"],
                "header_1": hit["entity"].get("header_1", ""),
                "header_2": hit["entity"].get("header_2", ""),
                "header_3": hit["entity"].get("header_3", ""),
            })

    if verbose:
        print(f"Milvus 混合检索 - 查询：{query}")
        print(f"返回 top {top_k} 结果：\n")

        for item in formatted:
            print(f"Score: {item['score']:.4f} | {item['content'][:200]}...")
            print("-" * 80)

    return formatted

# ==================== 4. 获取统计 ====================
def get_collection_stats(collection_name):
    stats = client.get_collection_stats(collection_name=collection_name)
    print(f"集合 {collection_name} 统计：{stats}")
    return stats

def get_all_collections():
    """
    获取 Milvus 中所有的集合名称
    返回：list[str] - 所有集合名称的列表
    """
    collections = client.list_collections()
    print(f"当前所有集合：{collections}")
    return collections

# ==================== 示例（测试 Milvus 操作） ====================
if __name__ == "__main__":

    # 测试创建/重置集合（会删库重建，仅用于开发自测）
    create_or_reset_collection(COLLECTION_NAME1)
    create_or_reset_collection(COLLECTION_NAME2)
    create_or_reset_collection(COLLECTION_NAME3)

    with open(r"docs\学校基本信息.md", encoding="utf-8") as f:
        raw_text1 = f.read()
    with open(r"docs\学生事务.md", encoding="utf-8") as f:
        raw_text2 = f.read()
    with open(r"docs\课程教务.md", encoding="utf-8") as f:
        raw_text3 = f.read()

    from split_helper import split_vehicle_manual

    chunks1 = split_vehicle_manual(raw_text1)
    chunks2 = split_vehicle_manual(raw_text2)
    chunks3 = split_vehicle_manual(raw_text3)

    query1 = "学校的校风是什么？"
    query2 = "四六级报名流程是什么？"
    query3 = "春季课表是什么？"

    bge_model = BgeModel(BGE_URL)

    embedding_chunks1 = compute_embeddings_for_chunks(chunks1, bge_model)
    embedding_chunks2 = compute_embeddings_for_chunks(chunks2, bge_model)
    embedding_chunks3 = compute_embeddings_for_chunks(chunks3, bge_model)

    insert_data(embedding_chunks1, doc_id="doc_001", collection_name=COLLECTION_NAME1)
    insert_data(embedding_chunks2, doc_id="doc_002", collection_name=COLLECTION_NAME2)
    insert_data(embedding_chunks3, doc_id="doc_003", collection_name=COLLECTION_NAME3)

    get_collection_stats(COLLECTION_NAME1)
    get_collection_stats(COLLECTION_NAME2)
    get_collection_stats(COLLECTION_NAME3)

    results1 = hybrid_search_from_milvus(query1, bge_model, top_k=5, collection_name=COLLECTION_NAME1)
    results2 = hybrid_search_from_milvus(query2, bge_model, top_k=5, collection_name=COLLECTION_NAME2)
    results3 = hybrid_search_from_milvus(query3, bge_model, top_k=5, collection_name=COLLECTION_NAME3)

    print(f"查询 {query1} 的结果：\n {results1}\n\n")
    print(f"查询 {query2} 的结果：\n {results2}\n")
    print(f"查询 {query3} 的结果：\n {results3}\n")

