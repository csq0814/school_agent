import streamlit as st
import json
from langchain_openai.chat_models import ChatOpenAI

from lay_helper import (
t,
on_language_change,
)
from session_helper import (
init_session_state,
get_current_conversation,
create_new_conversation,
switch_conversation,
delete_conversation,
save_conversations_to_redis
)


def session_manager():
    with st.sidebar:
        with st.expander("💬 对话历史"):
            # 新建对话按钮
            if st.button("➕ 新建对话", use_container_width=True):
                create_new_conversation()
                st.rerun()
            # 显示所有对话
            for conv_id, conv_data in st.session_state.conversations.items():
                col1, col2, col3 = st.columns([3, 1, 1])

                with col1:
                    # 对话标题按钮
                    is_current = conv_id == st.session_state.current_conversation_id
                    button_type = "primary" if is_current else "secondary"

                    if st.button(
                            conv_data['title'],
                            key=f"conv_{conv_id}",
                            use_container_width=True,
                            type=button_type
                    ):
                        switch_conversation(conv_id)
                        st.rerun()
                with col2:
                    # 编辑按钮
                    if st.button("✏️", key=f"edit_{conv_id}"):
                        # 切换编辑状态
                        if f"editing_{conv_id}" not in st.session_state:
                            st.session_state[f"editing_{conv_id}"] = True
                        else:
                            st.session_state[f"editing_{conv_id}"] = not st.session_state[f"editing_{conv_id}"]
                        st.rerun()
                with col3:
                    # 删除按钮
                    if st.button("🗑️", key=f"del_{conv_id}"):
                        delete_conversation(conv_id)
                        st.rerun()

                # 编辑标题区域
                if st.session_state.get(f"editing_{conv_id}", False):
                    new_title = st.text_input(
                        "新标题",
                        value=conv_data['title'],
                        key=f"input_{conv_id}",
                        label_visibility="collapsed"
                    )

                    col_confirm, col_cancel = st.columns(2)
                    with col_confirm:
                        if st.button("✓ 确定", key=f"confirm_{conv_id}", use_container_width=True):
                            if new_title.strip():
                                st.session_state.conversations[conv_id]['title'] = new_title.strip()
                                save_conversations_to_redis()
                            st.session_state[f"editing_{conv_id}"] = False
                            st.rerun()

                    with col_cancel:
                        if st.button("✗ 取消", key=f"cancel_{conv_id}", use_container_width=True):
                            st.session_state[f"editing_{conv_id}"] = False
                            st.rerun()

                st.caption(conv_data['created_at'])

            context_length = st.slider(
                "历史上下文条数",
                min_value=0,
                max_value=20,
                value=10,
                step=2,  # 每次增加2条（一问一答）
                help="选择使用最近多少条历史消息作为上下文"
            )

            return context_length

def total_tokens():
    # 显示当前对话的总 token 消耗
    if st.session_state.current_conversation_id:
        current_conv = st.session_state.conversations.get(st.session_state.current_conversation_id)
        if current_conv:
            total_tokens = current_conv.get('total_tokens', 0)
            st.markdown(f"### 📊 当前对话统计")
            # st.metric("总 Token 消耗", f"{total_tokens:,}")
            st.markdown(f"总 Token 消耗: {total_tokens:,}", help="Token 统计")

            # 可选：显示消息数量
            message_count = len(current_conv.get('messages', []))
            st.caption(f"消息数: {message_count}")