from config import (
LLM_CONFIG,
EMBEDDING_CONFIG,
BGE_URL
)
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_correctness, context_recall,context_precision,faithfulness,answer_relevancy
# from ragas.metrics.collections import answer_correctness, context_recall, context_precision
# from ragas.metrics.collections import AnswerCorrectness, ContextRecall, ContextPrecision
from prompt_helper import remove_think_tags
from milvus_helper import hybrid_search_from_milvus, BgeModel
import os
import json
from answer_relevancy import answer_relevancy

SAVE_FILE = "rag_answers.json"
# 初始化
llm = ChatOpenAI(
        base_url=LLM_CONFIG["api_base_url"],
        model=LLM_CONFIG["model_name"],
        api_key=LLM_CONFIG["api_key"],
        temperature=LLM_CONFIG["temperature"],
        # max_tokens=LLM_CONFIG["max_tokens"],
        top_p=1.0
        )
embed_model = OpenAIEmbeddings(
    openai_api_base=EMBEDDING_CONFIG["api_base_url"],
    openai_api_key=EMBEDDING_CONFIG["api_key"],
    model=EMBEDDING_CONFIG["model_name"]
    )
data = {
    'question': [
        "河南科技学院的地址和邮政编码是多少?",
        "河南科技学院的校训是？",
        "河南科技学院的校风是？",
        "百农精神是什么？",
        "河南科技学院的现党委书记是谁？",
        "第一学期新生报到时间是？",
        "夏季的第二节课的上课时间？",
        "学生违纪要如何处理？",
        "六级报名流程是什么？"
    ],
    'answer': [],
    'contexts': [],
    'ground_truth': [
        "河南科技学院的地址是新乡市华兰大道655号，邮编是453003",
        "河南科技学院的校训是崇德尚能，知行合一",
        "河南科技学院的校风是自立自强，求是创新",
        "百农精神是扎根大地，俯首为民的躬耕精神；艰苦奋斗，敬业奉献的赤诚品格；抱朴守拙，务本求真的朴实作风；守正创新，敢为人先的无畏气魄。",
        "河南科技学院的现党委书记是宋亚伟",
        "第一学期新生报到时间是9月6日-7日",
        "夏季的第二节课的上课时间是8:55-9:40",
        """根据《河南科技学院学生违纪处理办法》，处理流程大致如下：

            **一、证据收集**
            由违纪学生所在学院或相关职能部门负责收集书证、物证、证人证言、视听资料、当事人陈述等材料。
            
            **二、调查核实**
            - 本学院违纪：由所在学院负责调查
            - 跨学院违纪：由学生处和相关学院组成联合调查组
            
            **三、告知与申辩**
            学生处审查材料后下达"学生违纪拟处理意见告知书"，学生或代理人须在 3个工作日内 陈述和申辩，逾期视为认同或放弃权利。
            
            **四、审批决定**
            - 警告、严重警告、记过、留校察看：报学校主管领导批准
            - 开除学籍：由校长办公会或校长授权的专门会议决定
            
            **五、出具决定书**
            处分决定书须送交本人或公告，开除学籍的还需报河南省教育厅备案。
            
            **六、申诉途径**
            - 对处分有异议：10日内向学校学生申诉处理委员会提出书面申诉
            - 委员会须在15日内作出复查结论
            - 对复查仍有异议：15个工作日内可向河南省教育厅申诉
            
            **七、处分期限与解除**
            - 警告、严重警告：6个月
            - 记过、留校察看：12个月
            - 期满前两周由学生本人提出书面申请，经学院和学校审批后解除
            - 解除后评优、奖助学金等权益不再受影响
        """,
        """六级报名流程如下：

            确认资格：具备本校学籍的符合年级要求的学生，且CET4成绩达到425分及以上。
            
            报名时间：2024-03-21 14:00 至 2024-03-26 12:00。
            
            报名方式：登录 http://cet-bm.neea.edu.cn 完成注册、资格查验、个人信息及照片核对。
            
            缴费：报名后24小时内完成缴费（25元/次），否则报名科目将被系统删除，需重新报考。
            
            打印准考证：牢记账号密码，按时打印准考证。
            
            参加考试：2024年06月15日，携带准考证、学生证或一卡通、第二代身份证参加考试。
            
            查询成绩：成绩发布后25个工作日后，登录 www.neea.edu.cn 查看下载电子成绩单。
        """
    ]
}
data2 = {
    'question': [
        "河南科技学院的地址和邮政编码是多少?",
        "河南科技学院的校训是？",
        "河南科技学院的校风是？",
        "百农精神是什么？",
        "河南科技学院的现党委书记是谁？",
        "第一学期新生报到时间是？",
        "夏季的第二节课的上课时间？",
        "学生违纪要如何处理？",
        "六级报名流程是什么？"
    ],
    'collection': [
        "school_information",
        "school_information",
        "school_information",
        "school_information",
        "school_information",
        "course_administration",
        "course_administration",
        "student_affairs",
        "student_affairs"
    ]
}
bge_model = BgeModel(BGE_URL)

def response(user_intput,top_k, target_collection):
    rag_result = hybrid_search_from_milvus(
        query=user_intput,
        bge_model=bge_model,
        top_k=top_k,
        verbose=False,
        collection_name=target_collection
    )

    contexts = [hit['content'] for hit in rag_result]
    prompt = f"""
    你是一位严谨、准确的高级人工智能助手。请严格基于【知识库检索结果】中的内容回答用户的问题。

    要求：
    1. 回答必须**准确、完整、结构清晰**，不得添加任何知识库中没有的信息。
    2. 语言简洁规范，避免口语化。
    3. 如果知识库中包含多个相关信息，请将它们整理成清晰的列表或分点形式，便于阅读。
    4. 最终输出**只包含答案本身**，不要添加任何前缀、后缀、解释或额外说明（如“根据检索结果...”、“答案如下：”等）。

    【用户输入】
    {user_intput}

    【知识库检索结果】
    {rag_result}
    
    回答示例：
    河南科技学院的教风是严于修身，勤于治学
    河南科技学院的学风是勤学善思，明辨笃行

    请直接给出简洁、准确、结构化的回答：
    """

    answer = llm.invoke(prompt)
    answer = remove_think_tags(answer.content)
    return answer, contexts

def ai_evaluate(data):
    dataset = Dataset.from_dict(data)
    score = evaluate(
        dataset=dataset,
        metrics=[
            answer_correctness,
            context_recall,
            context_precision,
            faithfulness,
            answer_relevancy
        ],
        llm=llm,
        embeddings=embed_model
    )
    df = score.to_pandas()

    # 保存评估分数到 CSV
    df.to_csv("ragas_score.csv", index=False, encoding="utf-8-sig")
    print("\n评估完成，结果已保存至 ragas_score.csv")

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
        print(f"  Answer Correctness: {row.get('answer_correctness', 0):.4f}")
        print(f"  Context Recall: {row.get('context_recall', 0):.4f}")
        print(f"  Context Precision: {row.get('context_precision', 0):.4f}")
        print(f"  Faithfulness: {row.get('faithfulness', 0):.4f}")
        print(f"  Answer Relevancy: {row.get('answer_relevancy', 0):.4f}")
    print("\n=== 平均分数 ===")
    avg_answer_correctness = df['answer_correctness'].mean()
    avg_context_recall = df['context_recall'].mean()
    avg_context_precision = df['context_precision'].mean()
    avg_faithfulness = df['faithfulness'].mean()
    avg_answer_relevancy = df['answer_relevancy'].mean()

    print(f"Answer Correctness (平均): {avg_answer_correctness:.4f}")
    print(f"Context Recall (平均): {avg_context_recall:.4f}")
    print(f"Context Precision (平均): {avg_context_precision:.4f}")
    print(f"Faithfulness (平均): {avg_faithfulness:.4f}")
    print(f"Answer Relevancy (平均): {avg_answer_relevancy:.4f}")

# ====================== 加载或生成回答 ======================
if os.path.exists(SAVE_FILE):
    print(f"检测到已保存的结果文件 {SAVE_FILE}，直接加载以进行评估...")
    with open(SAVE_FILE, 'r', encoding='utf-8') as f:
        saved_data = json.load(f)

    answer_list = saved_data.get("answers", [])
    contexts_list = saved_data.get("contexts", [])
    print(f"成功加载 {len(answer_list)} 条已保存的回答结果。")

else:
    print("未找到保存的结果文件，开始生成回答...")
    answer_list = []
    contexts_list = []
    count = 0

    for question, collection in zip(data2["question"], data2["collection"]):
        print(f"正在处理第 {count} 个问题：{question}\n")

        answer, contexts = response(question,5, collection)

        answer_list.append(answer)
        contexts_list.append(contexts)

        print(f"回答为：{answer}\n")
        print("-" * 100)
        count += 1

    # 保存结果到文件，方便下次直接使用
    saved_data = {
        "answers": answer_list,
        "contexts": contexts_list
    }
    with open(SAVE_FILE, 'w', encoding='utf-8') as f:
        json.dump(saved_data, f, ensure_ascii=False, indent=2)

    print(f"所有回答生成完成，已保存至 {SAVE_FILE}，下次可直接加载进行评估。")

# ====================== 构建 Dataset 并评估 ======================
data["answer"] = answer_list
data["contexts"] = contexts_list
ai_evaluate(data)
