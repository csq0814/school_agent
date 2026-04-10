import streamlit as st
from langchain_community.callbacks import get_openai_callback
import time
from langchain_openai.chat_models import ChatOpenAI
from session_helper import (
    get_current_conversation,
    save_conversations_to_redis,
    redis_client
)
from lay_helper import (
    t,
    on_language_change,
)
from config import LLM_CONFIG
from knowledge_base import knowledge_choice
from langgraph_agent import create_agent_graph
import uuid
import os


def save_workflow_image_to_redis(image_path):
    """
    保存工作流图片路径到 Redis

    Args:
        image_path: 图片文件路径
    """
    if redis_client and image_path:
        try:
            redis_client.set('workflow_image_path', image_path)
        except Exception as e:
            st.warning(f"保存工作流图片路径到 Redis 失败: {e}")


def generate_workflow_png():
    """
    生成 LangGraph 工作流的 PNG 图片

    Returns:
        str: 图片文件路径，如果生成失败返回 None
    """
    try:
        if "agent_graph" not in st.session_state:
            st.session_state.agent_graph = create_agent_graph()

        # 生成 PNG 字节数据
        png_bytes = st.session_state.agent_graph.get_graph().draw_mermaid_png(
            max_retries=2,
            retry_delay=2.0
        )

        # 生成唯一文件名
        output_path = f"langgraph_{str(uuid.uuid4())[:8]}.png"

        # 删除旧图片（如果存在）
        old_path = st.session_state.get('workflow_image_path')
        if old_path and os.path.exists(old_path):
            try:
                os.remove(old_path)
            except Exception:
                pass

        # 保存新图片
        with open(output_path, "wb") as f:
            f.write(png_bytes)

        # 更新会话状态
        st.session_state.workflow_image_path = output_path

        # 保存到 Redis
        save_workflow_image_to_redis(output_path)

        return output_path

    except Exception as e:
        st.error(f"❌ 生成图表失败: {str(e)}")
        st.info("💡 提示：请确保已安装 graphviz 系统依赖")
        return None


def display_workflow_diagram():
    """显示 LangGraph 工作流图表"""
    with st.expander("📊 查看工作流架构图", expanded=False):
        # 如果还没有生成图片，先生成
        if st.session_state.workflow_image_path is None:
            with st.spinner("🎨 正在生成工作流图..."):
                image_path = generate_workflow_png()
        else:
            image_path = st.session_state.workflow_image_path

        # 显示图片
        if image_path and os.path.exists(image_path):
            # 添加缩放控制
            zoom_level = st.slider(
                "🔍 缩放比例",
                min_value=0.1,
                max_value=2.0,
                value=0.2,
                step=0.1,
                help="调整图片显示大小"
            )

            # 计算显示宽度
            container_width = st.container()
            with container_width:
                st.image(
                    image_path,
                    caption="LangGraph 工作流架构图",
                    width=int(800 * zoom_level)  # 基础宽度 800px，根据缩放调整
                )

            # 提供重新生成和下载选项
            col1, col2, col3 = st.columns(3)

            with col1:
                if st.button("🔄 重新生成图表", use_container_width=True):
                    # 删除旧图片（如果存在）
                    old_path = st.session_state.get('workflow_image_path')
                    if old_path and os.path.exists(old_path):
                        try:
                            os.remove(old_path)
                        except Exception:
                            pass
                    st.session_state.workflow_image_path = None
                    st.rerun()

            with col2:
                with open(image_path, "rb") as f:
                    st.download_button(
                        label="📥 下载 PNG 图片",
                        data=f.read(),
                        file_name=os.path.basename(image_path),
                        mime="image/png",
                        use_container_width=True
                    )

            with col3:
                st.caption(f"当前缩放: {int(zoom_level * 100)}%")
        else:
            st.warning("⚠️ 图表文件不存在，请点击重新生成")



def chat_history():
    current_conv = get_current_conversation()

    # 显示对话历史
    chat_container = st.container()
    with chat_container:
        for message in current_conv['messages']:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                # 如果是 AI 消息且有统计信息
                if message["role"] == "assistant":
                    info_parts = []

                    if "tokens" in message:
                        tokens = message["tokens"]
                        info_parts.append(
                            f"📊 {tokens['total']} tokens "
                            f"(输入: {tokens['prompt']}, 输出: {tokens['completion']})"
                        )

                    if "elapsed_time" in message:
                        elapsed = message["elapsed_time"]
                        info_parts.append(f"⏱️ {elapsed:.2f}秒")

                    if info_parts:
                        st.caption(" | ".join(info_parts))
    return current_conv

def model_choice():
    with st.expander(t("model_settings")):
        # st.markdown(t("model_settings"))
        model = st.selectbox(
            t("model_select_label"),
            options=["Qwen3-32B-FP8", t("custom_model_label")]
        )

        if model == "Qwen3-32B-FP8":
            api_key = LLM_CONFIG['api_key']
            base_url = LLM_CONFIG['api_base_url']
        else:
            base_url = st.text_input("API URL:")
            api_key = st.text_input("API Key:", type="password")

        model_config = st.checkbox(t("mr_model_config_label"))
        if model_config:
            temperature = LLM_CONFIG['temperature']
            max_tokens = LLM_CONFIG['max_tokens']
            top_p = LLM_CONFIG['top_p']
            st.info(f"Temperature: {temperature}")
            st.info(f"Max Tokens: {max_tokens}")
            st.info(f"Top P: {top_p}")
        else:
            # Temperature 滑动条
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=0.7,
                step=0.01,
                help=t("temperature_help_label")
            )

            # Max Tokens 滑动条
            max_tokens = st.slider(
                "Max Tokens",
                min_value=1,
                max_value=4096,
                value=1024,
                step=1,
                help=t("max_tokens_help_label")
            )

            # Top P 滑动条
            top_p = st.slider(
                "Top P",
                min_value=0.0,
                max_value=1.0,
                value=1.0,
                step=0.01,
                help=t("top_p_help_label")
            )

        if api_key and base_url:
            llm = ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                streaming=True,
                stream_usage=True,
            )
        else:
            llm = None

        system_prompt_chat = st.text_area(
            t("system_prompt_chat_label"),
            height=100,
            key="system_prompt"
        )
        target_collection = knowledge_choice()

        return llm, system_prompt_chat, target_collection


def chat_input(system_prompt="你是一个有帮助的AI助手。", context_length=0):
    current_conv = chat_history()

    llm, system_prompt_chat, target_collection = model_choice()

    # 初始化 LangGraph
    if "agent_graph" not in st.session_state:
        st.session_state.agent_graph = create_agent_graph()

    # 显示工作流图表
    display_workflow_diagram()

    # 输入框
    user_input = st.chat_input("输入你的问题...")

    nothink_enabled = st.checkbox(
        "🧠 /nothink 模式",
        value=st.session_state.nothink_mode,
        key="nothink_checkbox",
        help="启用后，AI将以更直接的方式回答，不进行深度思考"
    )

    # 更新状态
    st.session_state.nothink_mode = nothink_enabled

    if user_input:

        # 获取最近的 n 条消息
        recent_messages = current_conv['messages'][-context_length:] if context_length > 0 else "无"

        # 构建初始状态
        initial_state = {
            "user_input": user_input,
            "zip_text": "",
            "detected_category": "",
            "target_collection": target_collection,
            "recent_messages": recent_messages,
            "search_result": [],
            "system_prompt": system_prompt_chat,
            "nothink_mode": st.session_state.nothink_mode,
            "llm_config": {
                "model": llm.model_name if llm else "Qwen3-32B-FP8",
                "api_key": llm.openai_api_key if llm else LLM_CONFIG['api_key'],
                "base_url": llm.openai_api_base if llm else LLM_CONFIG['api_base_url'],
                "temperature": llm.temperature if llm else LLM_CONFIG['temperature'],
                "max_tokens": llm.max_tokens if llm else LLM_CONFIG['max_tokens'],
                "top_p": llm.top_p if llm else LLM_CONFIG['top_p'],
            },
            "final_prompt": "",
            "full_response": "",
            "tokens_info": {},
            "elapsed_time": 0.0,
            "progress_status": "⏳正在进行意图识别"
        }

        # 显示用户消息
        with st.chat_message("user"):
            st.markdown(user_input)

        # 执行 LangGraph 工作流，带节点进度提示
        result = None
        with st.chat_message("assistant"):
            # 创建进度显示容器（用于累积显示所有节点状态）
            progress_container = st.container()

            # 开始计时
            start_time = time.time()

            # 使用 stream 模式执行
            with progress_container:
                status_placeholder = st.empty()  # A行：进度提示
                message_placeholder_1 = st.empty()  # B行：message1

                for state_snapshot in st.session_state.agent_graph.stream(
                        initial_state,
                        stream_mode="values"
                ):
                    status = state_snapshot.get("progress_status", "")
                    message1 = state_snapshot.get("detected_category", "")

                    if status:
                        status_placeholder.success(status)  # 覆盖更新A行
                    if message1:
                        message_placeholder_1.success(message1)  # 覆盖更新B行，只保留最新值
                    else:
                        message_placeholder_1.empty()  # 没有message1时清空B行

                    result = state_snapshot

            # 结束计时
            end_time = time.time()
            elapsed_time = end_time - start_time

            # 清空进度容器（在开始流式输出前清除所有进度提示）
            progress_container.empty()

            full_response = ""
            message_placeholder = st.empty()

            # 构建消息列表
            messages = [
                {"role": "system", "content": result["system_prompt"]},
                {"role": "user", "content": result["final_prompt"]}
            ]

            # 使用 OpenAI callback 追踪
            with get_openai_callback() as cb:
                # 流式输出
                for chunk in llm.stream(messages):
                    full_response += chunk.content
                    message_placeholder.markdown(full_response + "▌")

                message_placeholder.markdown(full_response)

                # 获取精确的 token 使用情况
                prompt_tokens = cb.prompt_tokens
                completion_tokens = cb.completion_tokens
                total_tokens = cb.total_tokens

        # 添加用户消息
        current_conv['messages'].append({
            "role": "user",
            "content": result["zip_text"]
        })

        # 更新对话标题（使用第一条消息的前20个字符）
        if current_conv['title'] == '新对话' and len(current_conv['messages']) == 1:
            current_conv['title'] = result["zip_text"][:10] + ('...' if len(user_input) > 10 else result["zip_text"])

        # 保存消息和 token 信息
        current_conv['messages'].append({
            "role": "assistant",
            "content": full_response,
            "tokens": {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "total": total_tokens
            },
            "elapsed_time": elapsed_time
        })

        # 更新总 token
        if 'total_tokens' not in current_conv:
            current_conv['total_tokens'] = 0
        current_conv['total_tokens'] += total_tokens

        save_conversations_to_redis()
        st.rerun()


