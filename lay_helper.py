import os
import json

import streamlit as st
# 加载翻译配置
def load_translations():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, 'language.json')
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        st.warning(f"翻译配置文件未找到: {config_path}")
        return {}
    except json.JSONDecodeError:
        st.error("翻译配置文件格式错误")
        return {}


translations = load_translations()


# 获取翻译文本的辅助函数
def t(key, default=None):
    """获取当前语言的翻译文本"""
    lang = st.session_state.get('language', 'zh')
    if default is None:
        default = key  # 如果没有找到翻译，返回 key 本身
    return translations.get(lang, {}).get(key, default)

# 中英文切换
def on_language_change():
    if 'lang_radio' in st.session_state:
        st.session_state.language = "en" if st.session_state.lang_radio == "English" else "zh"

