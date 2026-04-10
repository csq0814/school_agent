from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from langchain_openai.chat_models import ChatOpenAI
from intention_recognition import IntentRecognizer
from combine import CampusAssistant
from prompt_helper import get_prompt
from config import LLM_CONFIG


class AgentState(TypedDict):
    """LangGraph 的状态定义"""
    user_input: str  # 用户原始输入
    zip_text: str  # 压缩后的文本
    detected_category: str  # 意图类别
    target_collection: Optional[str]  # 目标知识库集合
    recent_messages: List[Dict]  # 最近的历史消息
    search_result: Dict[str, List[Dict]]  # 知识库检索结果
    system_prompt: str  # 系统提示词
    nothink_mode: bool  # 是否启用 nothink 模式
    llm_config: Dict  # LLM 配置
    final_prompt: str  # 最终生成的提示词
    full_response: str  # AI 完整回复
    tokens_info: Dict  # Token 统计信息
    elapsed_time: float  # 响应时间
    progress_status: str  # 当前进度状态（用于UI显示）

def intent_recognition_node(state: AgentState) -> AgentState:
    """节点1：意图识别"""
    recognizer = IntentRecognizer()
    result = recognizer.recognize(state["user_input"])

    return {
        **state,
        "zip_text": result["压缩文本"],
        "detected_category": result["意图列表"],
        "progress_status": "✅ 意图识别完成"
    }


def knowledge_search_node(state: AgentState) -> AgentState:
    """节点2：知识库检索"""
    assistant = CampusAssistant()

    # 处理目标集合
    target_collection = state.get("target_collection")
    if target_collection == "AI自动选择知识库":
        target_collection = None

    # 获取知识库名称
    # collection_name = assistant.generate_answer(
    #     compressed_text=state["zip_text"],
    #     intent_list=state["detected_category"],
    #     knowledge_results=state["search_result"],
    # )

    # 执行检索
    search_result = assistant.search_knowledge_multi_intent(
        compressed_text=state["zip_text"],
        intent_list=state["detected_category"],
        top_k=3,
        custom_collection=target_collection
    )

    return {
        **state,
        "search_result": search_result,
        "progress_status": "✅ 知识库检索完成"
    }


def prompt_generation_node(state: AgentState) -> AgentState:
    """节点3：生成提示词"""
    # 根据 nothink 模式修改系统提示词
    system_prompt = state["system_prompt"]
    if state.get("nothink_mode", False):
        system_prompt = "/nothink " + system_prompt

    # 生成结构化提示词
    assistant = CampusAssistant()
    prompt = assistant.generate_answer(
        compressed_text=state["zip_text"],
        intent_list=state["detected_category"],
        knowledge_results=state["search_result"],
        history_dialog=state["recent_messages"]
    )

    return {
        **state,
        "system_prompt": system_prompt,
        "final_prompt": prompt,
        "progress_status": "✅ 提示词生成完成"
    }


def llm_response_node(state: AgentState) -> AgentState:
    """节点4：LLM 流式响应（此节点返回状态，实际流式输出在外部处理）"""
    # 注意：实际的流式输出需要在 Streamlit 中处理
    # 这里只返回必要的配置信息
    return {
        **state,
        "llm_config": {
            "model": state.get("llm_config", {}).get("model", "Qwen3-32B-FP8"),
            "api_key": state.get("llm_config", {}).get("api_key", LLM_CONFIG["api_key"]),
            "base_url": state.get("llm_config", {}).get("base_url", LLM_CONFIG["api_base_url"]),
            "temperature": state.get("llm_config", {}).get("temperature", LLM_CONFIG["temperature"]),
            "max_tokens": state.get("llm_config", {}).get("max_tokens", LLM_CONFIG["max_tokens"]),
            "top_p": state.get("llm_config", {}).get("top_p", LLM_CONFIG["top_p"]),
        },
        "progress_status": "✅ 准备完成"
    }


def create_agent_graph():
    """创建 LangGraph 工作流"""
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("intent_recognition", intent_recognition_node)
    workflow.add_node("knowledge_search", knowledge_search_node)
    workflow.add_node("prompt_generation", prompt_generation_node)
    workflow.add_node("llm_response", llm_response_node)

    # 设置入口点
    workflow.set_entry_point("intent_recognition")

    # 添加边（连接节点）
    workflow.add_edge("intent_recognition", "knowledge_search")
    workflow.add_edge("knowledge_search", "prompt_generation")
    workflow.add_edge("prompt_generation", "llm_response")
    workflow.add_edge("llm_response", END)

    # 编译图
    app = workflow.compile()

    return app

