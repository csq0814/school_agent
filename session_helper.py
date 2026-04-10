import uuid
import redis
import json
from datetime import datetime
import streamlit as st
from config import REDIS_URL


def get_redis_client():
    """获取 Redis 客户端连接"""
    try:
        # 直接从 URL 创建连接
        r = redis.from_url(
            REDIS_URL,
            decode_responses=True
        )
        # 测试连接
        r.ping()

        # 临时禁用写保护（开发环境）
        # try:
        #     r.config_set('stop-writes-on-bgsave-error', 'no')
        # except Exception:
        #     pass  # 如果没权限就忽略

        return r
    except redis.ConnectionError as e:
        st.error(f"Redis 连接失败：{e}")
        return None
redis_client = get_redis_client()
# 保存到 Redis 的辅助函数
def save_conversations_to_redis():
    if redis_client:
        try:
            redis_client.set('conversations', json.dumps(st.session_state.conversations))
        except Exception as e:
            st.warning(f"保存到 Redis 失败: {e}")

# 初始化会话状态
def init_session_state():
    if st.session_state.conversations:
        if 'current_conversation_id' not in st.session_state:
            st.session_state.current_conversation_id = list(st.session_state.conversations.keys())[-1]
    else:
        # 没有历史对话才新建
        conversation_id = str(uuid.uuid4())
        st.session_state.conversations[conversation_id] = {
            'title': '新对话',
            'messages': [],
            'created_at': datetime.now().strftime('%Y-%m-%d %H:%M')
        }
        st.session_state.current_conversation_id = conversation_id

# 获取当前对话
def get_current_conversation():
    return st.session_state.conversations[st.session_state.current_conversation_id]

# 创建新对话
def create_new_conversation():
    # import traceback
    # traceback.print_stack()
    # print("按钮被点击了")
    conversation_id = str(uuid.uuid4())
    st.session_state.conversations[conversation_id] = {
        'title': '新对话',
        'messages': [],
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M')
    }
    st.session_state.current_conversation_id = conversation_id
    save_conversations_to_redis()

# 切换对话
def switch_conversation(conversation_id):
    st.session_state.current_conversation_id = conversation_id

# 删除对话
def delete_conversation(conversation_id):
    if len(st.session_state.conversations) > 1:
        del st.session_state.conversations[conversation_id]
        # 切换到第一个对话
        st.session_state.current_conversation_id = list(st.session_state.conversations.keys())[0]
        save_conversations_to_redis()