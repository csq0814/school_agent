import os
from typing import List
from langchain_core.documents import Document
import re
import json

from utils.split_helper import split_vehicle_manual
from utils.embedding_helper import (
    BgeModel,
    compute_embeddings_for_chunks
)

from utils.milvus_helper import (
    hybrid_search_from_milvus,
    insert_data,
    create_or_reset_collection,
    get_collection_stats
)
from utils.evaluation_helper import (
    ai_evaluate,
    generate_answer_from_rag
)

from test.test_queries import (
    TEST_DATA
)

# ==================== 配置 ====================
DOCS_PATH = "./docs/short.md"               # 你的文档路径
DOC_ID = "short_manual_001"                 # 文档唯一标识（用于去重插入）
QUERY = "补胎时要注意什么？"                # 测试查询
TOP_K = 5                                   # 返回前 k 条
BGE_URL = "http://1.194.201.134:50183"      # BGE-M3 服务地址

bge_model = BgeModel(BGE_URL)

#去除大模型返回的<think>标签
def remove_think_tags(text):
    """移除 <think>...</think> 标签及其内容，并清理多余空格"""
    # 移除 <think>...</think> 标签及其内容（支持多行）
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    # 移除多余的空白字符（包括换行符）
    text = re.sub(r'\s+', ' ', text)
    # 移除首尾空格
    text = text.strip()
    return text


def evaluate_with_ai(use_cache=False):
    """使用 TEST_DATA 中的问题进行检索并用 AI 评估"""
    print("\n=== 开始 AI 评估流程 ===")

    cache_file = "eval_data_cache.json"
    eval_data = {
        'question': [],
        'answer': [],
        'ground_truth': [],
        'contexts': []
    }

    # 如果启用缓存且缓存文件存在，直接加载
    if use_cache and os.path.exists(cache_file):
        print(f"从缓存文件 {cache_file} 加载数据...")
        with open(cache_file, 'r', encoding='utf-8') as f:
            eval_data = json.load(f)
        print(f"已加载 {len(eval_data['question'])} 条数据")
        print("\n=== 调用 AI 进行评估 ===")
        ai_evaluate(eval_data)
        return

    questions = TEST_DATA['question']
    ground_truths = TEST_DATA['ground_truth']

    for i, query in enumerate(questions):
        print(f"\n处理问题 {i + 1}/{len(questions)}: {query}")

        # 从 Milvus 检索相关上下文
        milvus_results = hybrid_search_from_milvus(
            query=query,
            bge_model=bge_model,
            top_k=2,  # 检索 2 个最相关的 chunk
            filter_expr=f"doc_id == '{DOC_ID}'",
            verbose=True  # 改为 True 看看是否有输出
        )

        # 提取检索到的文本内容
        retrieved_contexts = [item.get("content", "") for item in milvus_results]

        # print(f"  检索到 {len(retrieved_contexts)} 个上下文片段")

        if len(retrieved_contexts) == 0:
            print(f"  ⚠️ 警告：未检索到任何内容，跳过此问题")
            continue

        # print(f"  正在调用大模型生成回答...")
        try:
            generated_answer = generate_answer_from_rag(query, retrieved_contexts)
            generated_answer = remove_think_tags(generated_answer)
            # print(f"  生成回答成功：{generated_answer[:50]}...")
        except Exception as e:
            print(f"  ❌ 生成回答时出错：{e}")
            generated_answer = "无法生成回答"

        # 添加到评估数据
        eval_data['question'].append(query)
        eval_data['answer'].append(generated_answer)
        eval_data['ground_truth'].append(ground_truths[i])
        eval_data['contexts'].append(retrieved_contexts)

        # 实时保存缓存
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(eval_data, f, ensure_ascii=False, indent=2)
        # print(f"  ✓ 已保存到缓存文件 {cache_file}")

    # 调用 AI 评估
    if len(eval_data['question']) > 0:
        print("\n=== 调用 AI 进行评估 ===")
        ai_evaluate(eval_data)
    else:
        print("\n❌ 没有收集到任何评估数据，无法进行评估")

# ==================== 主流程 ====================
def rag_pipeline():
    print("=== RAG 完整流程开始 ===")

    # 步骤 1: 读取原始文档
    print(f"读取文档: {DOCS_PATH}")
    with open(DOCS_PATH, encoding="utf-8") as f:
        raw_text = f.read()

    # 步骤 2: 切分文档
    chunks: List[Document] = split_vehicle_manual(raw_text)
    print(f"切分完成，共 {len(chunks)} 个 chunk")

    # # 步骤 3: 初始化 BGE-M3 模型
    # bge_model = BgeModel(BGE_URL)

    # 步骤 4: 计算所有 chunk 的 embedding（dense + sparse）
    print("开始计算 embedding...")
    embeddings_list = compute_embeddings_for_chunks(
        chunks=chunks,
        bge_model=bge_model
    )
    print("embedding 计算完成")

    # 步骤 5: 创建/重置 Milvus 集合（只需第一次或需要重置时运行）
    # 建议：第一次运行时执行，之后可注释掉
    print("检查/创建 Milvus 集合...")
    create_or_reset_collection()

    # 步骤 6: 将 embedding 插入 Milvus（自动删除旧 doc_id 数据）
    print(f"插入数据到 Milvus (doc_id={DOC_ID})...")
    insert_data(
        embeddings_list=embeddings_list,
        doc_id=DOC_ID
    )

    # 步骤 7: 从 Milvus 执行混合检索
    print("\n=== 从 Milvus 进行混合检索 ===")
    milvus_results = hybrid_search_from_milvus(
        query=QUERY,
        bge_model=bge_model,
        top_k=TOP_K,
        filter_expr=f"doc_id == '{DOC_ID}'"  # 只检索当前文档
    )

    # 步骤 8: （可选）本地混合检索测试（对比验证）
    # print("\n=== 本地混合检索测试（不依赖 Milvus） ===")
    # local_results = hybrid_search_local(
    #     query=QUERY,
    #     chunks=chunks,
    #     bge_model=bge_model,
    #     top_k=TOP_K
    # )

    # 步骤 9: 查看 Milvus 统计信息
    print("\n=== Milvus 集合统计 ===")
    stats = get_collection_stats()

    print("\n=== 流程完成 ===")

def ai_evaluate(data):
    dataset = Dataset.from_dict(data)
    score = evaluate(
        dataset=dataset,
        metrics=[
            context_recall,
            context_precision,
            faithfulness,
            answer_relevancy
        ],
        llm=llm_eva,
        embeddings=embed_model
    )
    df = score.to_pandas()

    print("\n=== 评估结果详情 ===")

    # 创建格式化输出
    for idx, row in df.iterrows():
        print(f"\n【样本 {idx + 1}】")
        print(f"  问题：{row['user_input']}")

        # 截断过长的文本
        contexts = row.get('retrieved_contexts', '')
        if isinstance(contexts, list):
            contexts_str = ' | '.join([c[:30] + '...' if len(c) > 30 else c for c in contexts])
        else:
            contexts_str = str(contexts)[:60] + '...' if len(str(contexts)) > 60 else str(contexts)
        print(f"  检索上下文：{contexts_str}")

        response = row.get('response', '')
        # response_str = response[:50] + '...' if len(response) > 50 else response
        response_str = response[:]
        print(f"  回答：{response_str}")

        print(f"  标准答案：{row.get('reference', '')}")
        print(f"  Context Recall: {row.get('context_recall', 0):.4f}")
        print(f"  Context Precision: {row.get('context_precision', 0):.4f}")
        print(f"  Faithfulness: {row.get('faithfulness', 0):.4f}")
        print(f"  Answer Relevancy: {row.get('answer_relevancy', 0):.4f}")
    print("\n=== 平均分数 ===")
    avg_context_recall = df['context_recall'].mean()
    avg_context_precision = df['context_precision'].mean()
    avg_faithfulness = df['faithfulness'].mean()
    avg_answer_relevancy = df['answer_relevancy'].mean()

    print(f"Context Recall (平均): {avg_context_recall:.4f}")
    print(f"Context Precision (平均): {avg_context_precision:.4f}")
    print(f"Faithfulness (平均): {avg_faithfulness:.4f}")
    print(f"Answer Relevancy (平均): {avg_answer_relevancy:.4f}")

if __name__ == "__main__":
    rag_pipeline()

    evaluate_with_ai(False)