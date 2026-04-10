import json
import sys
from pathlib import Path
from typing import Dict, List, Generator
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).parent))

from config import INTENT_CONFIG, LLM_CONFIG, BGE_URL, MILVUS_URI
from milvus_helper import BgeModel, hybrid_search_from_milvus, COLLECTION_NAME1, COLLECTION_NAME2, COLLECTION_NAME3, get_all_collections
from prompt_helper import prompt_content_by_category, get_prompt
from intention_recognition import IntentRecognizer


class CampusAssistant:
    def __init__(self, custom_collection_mapping: Dict[str, str] = None):
        self.intent_recognizer = IntentRecognizer()
        self.bge_model = BgeModel(BGE_URL)
        self.llm = ChatOpenAI(
            base_url=LLM_CONFIG["api_base_url"],
            model=LLM_CONFIG["model_name"],
            api_key=LLM_CONFIG["api_key"],
            streaming=True
        )
        self.default_collection_mapping = {
            "学校基本信息": COLLECTION_NAME1,
            "学生事务": COLLECTION_NAME2,
            "课程教务": COLLECTION_NAME3
        }
        ## # 如果用户传了自定义映射就用自定义，否则用默认
        self.collection_mapping = custom_collection_mapping if custom_collection_mapping else self.default_collection_mapping

    def get_available_collections(self) -> List[str]:
        """
        获取所有可用的数据库表名
        """
        return get_all_collections()

    def update_collection_mapping(self, new_mapping: Dict[str, str]):
        """
        更新意图类别到数据库表名的映射
        参数：
            new_mapping: 新的映射字典，例如 {"查询": "new_query_base", "咨询": "new_consultation_base"}
        """
        self.collection_mapping.update(new_mapping)
        print(f"已更新数据库映射：{self.collection_mapping}")
     ## 输入：用户问题、意图类别;动作：去对应知识库混合检索相关知识;输出：找到的知识库内容
    def search_knowledge(self, compressed_text: str, intent_category: str, top_k: int = 5, custom_collection: str = None) -> List[Dict]:
        if custom_collection:
            collection_name = custom_collection
        else:
            collection_name = self.collection_mapping.get(intent_category, COLLECTION_NAME1)
        results = hybrid_search_from_milvus(
            query=compressed_text,
            bge_model=self.bge_model,
            top_k=top_k,
            collection_name=collection_name,
            verbose=False
        )
        return results

        ## 根据传入的意图列表，分别去对应的知识库检索答案；如果指定了自定义知识库，就只查自定义库，忽略意图列表

    def search_knowledge_multi_intent(
            self,
            compressed_text: str,
            intent_list: List[str],
            top_k: int = 3,
            custom_collection: str = None
    ) -> Dict[str, List[Dict]]:
        """
        多意图知识检索
        参数：
            compressed_text: 压缩后的文本
            intent_list: 意图列表
            top_k: 每个知识库返回的结果数量
            custom_collection: 自定义知识库（可选）
        返回：
            {
                "意图1": [检索结果列表],
                "意图2": [检索结果列表],
                ...
            }
        """
        ## 创建空字典，用来存储所有意图的检索结果
        all_results = {}
        if "闲聊" in intent_list and len(intent_list)==1:
            return all_results
        ## 判断是否传入了自定义知识库
        if custom_collection:
            results = hybrid_search_from_milvus(
                query=compressed_text,
                bge_model=self.bge_model,
                top_k=top_k,
                collection_name=custom_collection,
                verbose=False
            )
            all_results["自定义知识库"] = results
        else:
            ## 没有自定义库（遍历意图列表检索）
            for intent in intent_list:
                if intent == "闲聊":
                    continue
                ## 从意图-库名映射表中获取对应的Milvus集合名
                collection_name = self.collection_mapping.get(intent)
                ## 如果能找到对应的知识库，才执行检索
                if collection_name:
                    results = hybrid_search_from_milvus(
                        query=compressed_text,
                        bge_model=self.bge_model,
                        top_k=top_k,
                        collection_name=collection_name,
                        verbose=False
                    )
                    ## 把当前意图的结果存入总字典
                    all_results[intent] = results

        return all_results


    ## 把检索到的知识 + 用户问题发给大模型;流式返回回答
    # def generate_answer(self, intent_category, custom_collection) -> Generator:
    #     knowledge_snippet = custom_collection if custom_collection else self.collection_mapping.get(intent_category, COLLECTION_NAME1)
    #     # knowledge_snippet = "\n".join([item.get("content", "") for item in search_results[:3]])
    #     return knowledge_snippet

    def generate_answer(
            self,
            compressed_text: str,
            intent_list: List[str],
            knowledge_results: Dict[str, List[Dict]] = None,
            history_dialog: List = None
    ) -> str:
        """
        生成最终答案
        参数：
            compressed_text: 压缩后的文本
            intent_list: 意图列表
            knowledge_results: 多意图知识检索结果
            history_dialog: 历史对话
        返回：
            完整的提示词
        """
        if history_dialog is None:
            history_dialog = []

        if "闲聊" in intent_list and len(intent_list) == 1:
            knowledge_snippet = ""
        else:
            ## 非闲聊（拼接检索到的知识库内容）
            knowledge_parts = []
            ## 把上一步检索到的知识，整理成AI能看懂的格式
            ## 把所有意图的知识全部拼进同一个提示词里
            if knowledge_results:
                for intent, results in knowledge_results.items():
                    if results:
                        knowledge_parts.append(f"\n【{intent}相关知识】")
                        for i, item in enumerate(results[:3], 1):  ## 只取前三条结果
                            knowledge_parts.append(f"{i}. {item.get('content', '')}")

            knowledge_snippet = "\n".join(knowledge_parts) if knowledge_parts else ""
        ## 只取第一个意图作为主意图（用第一个意图的风格、格式、角色来回答，第二个意图的知识会全部放进提示词里）
        primary_intent = intent_list[0] if intent_list else "闲聊"

        prompt = get_prompt(
            detected_category=primary_intent,
            user_input=compressed_text,
            history_dialog=history_dialog,
            knowledge_snippet=knowledge_snippet
        )

        return prompt

    def search_result(self, user_input: str, custom_collection: str = None) -> Dict:
        """
        外部任意地方都能调用这个方法
        参数：
            user_input: 用户输入的问题
            custom_collection: 自定义的数据库表名（可选）
                            如果指定，则直接使用该数据库进行检索
                            如果不指定，则根据意图识别结果选择默认数据库
        """
        intent_result = self.intent_recognizer.recognize(user_input)
        compressed_text = intent_result["压缩文本"]
        intent_category = intent_result["意图类别"]

        search_results = self.search_knowledge(compressed_text, intent_category, custom_collection=custom_collection)
        return search_results
        # stream_gen = self.generate_answer(compressed_text, intent_category, search_results)

        # stream_gen = self.llm.stream(messages)

        return {
            "原始输入": user_input,
            "压缩文本": compressed_text,
            "意图类别": intent_category,
            "检索结果数": len(search_results),
            "使用的数据库": custom_collection if custom_collection else self.collection_mapping.get(intent_category, COLLECTION_NAME1),
            "回答": stream_gen
        }
if __name__ == "__main__":
    # assistant = CampusAssistant()
    # print("校园生活助手 (输入 'quit' 退出)")
    # print("=" * 60)
    #
    # while True:
    #     user_input = input("\n请输入您的问题: ").strip()
    #     if user_input.lower() == "quit":
    #         break
    #     if not user_input:
    #         continue
    #
    #     result = assistant.stream_answer(user_input,custom_collection="test123")
    #
    #     print(f"\n【压缩文本】{result['压缩文本']}")
    #     print(f"【意图类别】{result['意图类别']}")
    #     print(f"【检索结果数】{result['检索结果数']}")
    #     # print("\n【回答】\n{result['回答']}")
    #
    #     # # 逐字输出（任何地方都能这样迭代）
    #     for chunk in result["回答"]:
    #         print(chunk.content, end="", flush=True)
    #     print("\n" + "-" * 60)
    user_input = "河南科技学院的校训？"
    target_collection = None
    recognizer = IntentRecognizer()
    result = recognizer.recognize(user_input)
    detected_category = result["意图类别"]
    zip_text = result["压缩文本"]
    if target_collection == "AI自动选择知识库":
        target_collection = None

    assistant = CampusAssistant()
    target_collection = assistant.generate_answer(detected_category, target_collection)

    search_result = assistant.search_knowledge(compressed_text = zip_text, intent_category= detected_category, custom_collection=target_collection)
    print(search_result)