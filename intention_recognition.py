import json
import sys
from pathlib import Path
from typing import Dict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
sys.path.insert(0, str(Path(__file__).parent))
from config import INTENT_CONFIG, LLM_CONFIG

## 意图识别器
class IntentRecognizer:
    ## 创建大模型调用对象
    def __init__(self):
        self.llm = ChatOpenAI(
            base_url=LLM_CONFIG["api_base_url"],
            model=LLM_CONFIG["model_name"],
            api_key=LLM_CONFIG["api_key"],
            temperature=LLM_CONFIG["temperature"],
            max_tokens=LLM_CONFIG["max_tokens"]
        )
    ## 把配置里的意图规则，拼成一段自然语言文字，喂给大模型看
    def build_intent_description(self) -> str:
        desc = []
        for intent_type, intent_data in INTENT_CONFIG.items():
            examples_str = "、".join(intent_data["examples"][:3])
            desc.append(f"【{intent_data['name']}】{intent_data['description']}")
            desc.append(f"  示例：{examples_str}")
        return "\n".join(desc)

    def recognize(self, user_input: str) -> Dict:
        ## 获取拼接好的意图说明
        intent_desc = self.build_intent_description()
        ## 构建给大模型的提示词（指令）
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""你是一个意图识别专家。请分析用户输入，完成两个任务：

            任务1：压缩文本
            将用户输入的长文本压缩为一句简洁的话，只保留关键信息，去除冗余。
            压缩原则：
            1. 提取核心意图：用户想要做什么？
            2. 保留关键实体：人名、部门名、地点、时间、事件等
            3. 去除无关信息：背景描述、原因解释、无关细节
            4. 去除礼貌用语：你好、请问、麻烦您了等
            5. 保持语义完整：确保压缩后的句子能独立表达完整意思

            示例：
            输入：老师您好，我想问一下，就是那个图书馆，明天早上几点开门啊？我需要去借几本书，不知道时间合不合适。
            输出：明天图书馆几点开门？
            输入：你好，我想了解一下，就是那个选课系统，我应该怎么操作才能选到自己想要的课程呢？有没有什么具体的步骤？
            输出：选课的具体流程是什么？
            输入：请问教务处的联系电话是多少啊？我有点急事需要咨询一下，麻烦您了。
            输出：教务处联系电话是多少？
            输入：我是大三的学生，想申请奖学金，请问需要什么条件？
            输出：申请奖学金需要什么条件？

            任务2：多意图识别
            根据以下意图类别说明，识别用户输入中包含的所有意图：

            {intent_desc}

            识别规则：
            1. 仔细分析用户输入，识别其中包含的所有意图
            2. 一个输入可能包含多个意图，需要全部识别出来
            3. 如果输入不包含上述三类意图（学校基本信息、学生事务、课程教务），则归类为"闲聊"
            4. 按照意图在输入中出现的顺序排列

            请直接输出JSON格式，不要把思考过程放进json里面：
            {{{{
              "压缩文本": "压缩后的一句话",
              "意图数量": 识别出的意图数量,
              "意图列表": ["意图1", "意图2", ...]
            }}}}"""),
            ("user", "{user_input}")
        ])

        result = (prompt | self.llm).invoke({"user_input": user_input}).content.strip()
        ## 解析模型返回的 JSON
        try:
            json_start = result.find('{')
            json_end = result.rfind('}') + 1
            if json_start != -1 and json_end > json_start:
                json_str = result[json_start:json_end]
                return json.loads(json_str)
        except:
            pass
        ## 识别失败：兜底返回默认结果
        return {
            "压缩文本": user_input,
            "意图数量": 1,
            "意图列表": ["闲聊"]
        }


if __name__ == "__main__":
    ## 创建识别器对象
    recognizer = IntentRecognizer()
    print("校园生活助手 - 意图识别系统 (输入 'quit' 退出)")
    print("=" * 60)
    ## 无限循环，持续接收输入
    while True:
        user_input = input("\n请输入您的问题: ").strip()
        if user_input.lower() == 'quit':
            break
        if not user_input:
            continue
            ## 调用识别方法
        result = recognizer.recognize(user_input)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print("-" * 60)
