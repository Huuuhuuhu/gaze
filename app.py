import streamlit as st
from pages.shared import (
    apply_global_style, render_navbar, render_footer,
    get_current_model_type, set_current_model_type
)
import config

apply_global_style()
render_navbar()

st.markdown('<div class="content-spacer"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-container">', unsafe_allow_html=True)

st.markdown("""
<div class="title-wrapper";>
  <h1>注视估计系统</h1>
</div>
""", unsafe_allow_html=True)

# 页面跳转按钮
st.markdown("""
<div class="button-card">
  <div class="button-container">
    <a href="/point" target="_self">
      <button class="custom-button">
        <span class="button-icon">🎯</span>九点校准
      </button>
    </a>
    <a href="/realtime" target="_self">
      <button class="custom-button">
        <span class="button-icon">👁️</span>实时注视估计
      </button>
    </a>
  </div>
</div>
""", unsafe_allow_html=True)

# 获取当前选择的模型类型
current_model = get_current_model_type()
model_options = list(config.MODEL_CONFIGS.keys())
selected_model_index = model_options.index(current_model) if current_model in model_options else 0

# 模型选择卡片 - 风格与上方按钮卡片保持一致
st.markdown("""
<div class="button-card">
  <div style="width: 100%;">
    <h3 style="text-align: center; margin-top: 0; margin-bottom: 1.5rem;">选择模型</h3>
""", unsafe_allow_html=True)

# 创建模型选择下拉框
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    model_display_options = []
    for model in model_options:
        desc = config.MODEL_CONFIGS[model]['description']
        model_display_options.append(f"{model} - {desc}")

    selected_model_display = st.selectbox(
        label="",
        options=model_display_options,
        index=selected_model_index,
        key="model_selector"
    )

    # 从显示选项中提取模型类型
    selected_model = model_options[model_display_options.index(selected_model_display)]

    # 如果选择的模型发生变化，更新全局变量
    if selected_model != current_model:
        set_current_model_type(selected_model)
        st.success(f"已切换到模型: {selected_model}")

# 显示模型信息卡片
st.markdown(f"""
    <div style="background-color: #f8f9fa; padding: 1rem; border-radius: 0.5rem; margin-top: 1rem; margin-bottom: 1rem;">
        <h4 style="margin-top: 0;">当前模型: {selected_model}</h4>
        <p>{config.MODEL_CONFIGS[selected_model]['description']}</p>
        <p>输入尺寸: {config.MODEL_CONFIGS[selected_model]['input_size']}</p>
    </div>
""", unsafe_allow_html=True)

# 关闭卡片容器
st.markdown("""
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
render_footer()