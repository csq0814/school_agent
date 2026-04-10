import streamlit as st
import json
import redis
import os
from lay_helper import (
t,
on_language_change
)
from session_helper import (
init_session_state,
redis_client
)
from side2 import (
session_manager,
total_tokens
)
from chat3 import (
chat_input
)
from knowledge_base import knowledge_base

def set_page(p):
    """解决按钮高亮延迟"""
    st.session_state.page = p

if __name__ == "__main__":
    st.set_page_config(page_title="校园生活助手", layout="wide")
    # 初始化
    if 'language' not in st.session_state:
        st.session_state.language = "zh"  # 默认中文
    if "page" not in st.session_state:
        st.session_state.page = "首页"

    # 会话记录
    if 'conversations' not in st.session_state:
        # 从 Redis 加载所有会话
        conversations_data = redis_client.get('conversations')
        if conversations_data:
            st.session_state.conversations = json.loads(conversations_data)
        else:
            st.session_state.conversations = {}

    # 会话消耗统计
    if "usage_stats" not in st.session_state:
        st.session_state.usage_stats = {}

    # /nothink 选项（持久化状态）
    if 'nothink_mode' not in st.session_state:
        st.session_state.nothink_mode = False

    if "doc_num" not in st.session_state:
        st.session_state.doc_num = 1

    # 工作流图片
    if 'workflow_image_path' not in st.session_state:
        # st.session_state.workflow_image_path = None
        if redis_client:
            try:
                saved_path = redis_client.get('workflow_image_path')
                if saved_path and os.path.exists(saved_path):
                    st.session_state.workflow_image_path = saved_path
                else:
                    st.session_state.workflow_image_path = None
            except Exception:
                st.session_state.workflow_image_path = None
        else:
            st.session_state.workflow_image_path = None

    # 初始化会话状态
    init_session_state()

    # 侧边栏
    with st.sidebar:
        st.title("校园生活助手")
        # 语言切换单选组件
        lang = st.radio(
            t("language_label"),
            options=["中文", "English"],
            key="lang_radio",
            on_change=on_language_change
        )

        pages = [
            "首页",
            "AI对话",
            "知识库"
            # "设置"
        ]

        # 遍历页面
        for p in pages:
            btn_type = "primary" if st.session_state.page == p else "secondary"
            st.button(
                p, # 按钮名称
                type=btn_type, # 样式
                use_container_width=True, # 宽度自动撑满所在容器
                on_click=set_page, # 按钮被点击后的回调（callback）函数
                args=(p,) # 给回调函数传递参数的元组，等同调用 set_page(p)
            )

        context_length = session_manager()

        # 当前对话Token统计
        total_tokens()

    # ===== 右侧主内容区（根据 session_state 切换） =====
    if st.session_state.page == "首页":
        st.title("欢迎来到首页")
        st.write("这里是首页内容")

    elif st.session_state.page == "AI对话":
        st.title(t("ai_chat_tab"))
        chat_input(context_length = context_length)

    elif st.session_state.page == "知识库":
        knowledge_base()


