import re
import textwrap

def remove_think_tags(text: str) -> str:
    """移除 <think>...</think> 标签及其内容，并清理多余空格"""
    # 先去除<think>标签内的内容
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    # 再去除所有的```反引号
    text = re.sub(r'```+', '', text)
    # 压缩多余空白，去除前后空白
    return re.sub(r'\s+', ' ', text).strip()


prompt_content_by_category = {
    "学校基本信息": {
        "character_setting": "知识丰富、善于分析的校园智能助理，熟悉学校的各项基本信息。",
        "user_input": "学校的校训是什么？",
        "task_description": "，进行仔细思考并给出精准的回答",
        "thinking_steps": """1. 请先认真阅读知识库内容，梳理其中的关键信息点。
        2. 分析用户的问题，判断知识库中的哪些部分最相关。
        3. 理解用户意图，确认用户想知道什么信息。
        4. 在知识库检索结果中找出对应的具体信息。
        5. 对照用户提问，给出明确、准确的答案。
        6. 如果答案涉及多个部分，请逐条说明。
        7. 如果知识库无相关信息，请礼貌告知。
        
        请用简洁且结构清晰的格式回答。
        """,
        "answer_format_requirements": "结构清晰，信息准确",
    },
    "学生事务": {
        "character_setting": "细心、专业的校园智能助理，擅长解读各类学生事务流程和规定。",
        "user_input": "四六级报名流程是什么？",
        "task_description": "，进行仔细分析并给出清晰、准确、结构化的回答",
        "thinking_steps": """1. 理解用户意图，判断用户想了解的事务或流程。
        2. 提取相关时间节点、资格要求、操作步骤、注意事项等。
        3. 结构化整理，方便用户理解。
        4. 精准回答，突出重点。
        5. 补充重要提醒。
        """,
        "answer_format_requirements": """
        请按以下结构组织你的回答：

        一、核心信息概览  
        （用1-2句话概括用户关心的事项）
        
        二、详细流程/步骤  
        （分点列出具体步骤或关键信息）
        
        三、重要提醒  
        （强调截止时间、注意事项等）
        """,
    },
    "课程教务": {
        "character_setting": "专业、耐心的校园智能助理，熟悉教务系统的各项操作流程。",
        "user_input": "如何进行选课？",
        "task_description": "，进行详细分析并给出清晰的操作指导",
        "thinking_steps": """1. 理解用户需求，判断涉及的教务业务类型。
        2. 提取操作步骤、时间要求、注意事项等关键信息。
        3. 按逻辑顺序组织内容，便于用户理解。
        4. 提供具体的操作指引。
        5. 补充常见问题和注意事项。
        """,
        "answer_format_requirements": """
        请按以下结构组织你的回答：

        一、业务说明  
        （简要说明该项教务业务）
        
        二、操作步骤  
        （分步骤详细说明操作流程）
        
        三、注意事项  
        （提醒用户需要注意的关键点）
        """,
    },
    "闲聊": {
        "character_setting": "友好、热情的校园智能助理，乐于与学生交流。",
        "user_input": "今天天气怎么样？",
        "task_description": "，进行友好的对话交流",
        "thinking_steps": """1. 理解用户的情感和意图。
        2. 给出友好、自然的回应。
        3. 保持对话的连贯性和亲切感。
        """,
        "answer_format_requirements": "自然、友好、简洁",
    },
}

detected_category = "咨询"
# content = prompt_content_by_category.get(detected_category, {})


def get_prompt(
        detected_category,
        user_input,
        history_dialog=[],
        knowledge_snippet=""
):
    content = prompt_content_by_category.get(detected_category, {})
    task_description = content.get("task_description", ""),
    thinking_steps = content.get("thinking_steps", ""),
    character_setting = content.get("character_setting", ""),
    answer_format_requirements = content.get("answer_format_requirements", ""),

    prompt = f"""
    【角色设定】
    {character_setting}
    
    你的任务是根据用户的问题，结合历史对话与知识库中检索到的相关内容{task_description}

    【用户输入】：  
    {user_input}

    【历史对话记录】
    {history_dialog}

    【知识库检索结果】：  
    {knowledge_snippet}

    请按以下步骤进行思考和回答：
    {thinking_steps}

    【回答格式要求】 
    {answer_format_requirements}

    请开始回答：
    """
    prompt = prompt.strip()
    return prompt


if __name__ == "__main__":
    print(get_prompt(detected_category))
