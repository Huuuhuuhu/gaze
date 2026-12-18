import streamlit as st
import sys
import cv2
import numpy as np
import time
import torch
from pathlib import Path
from sklearn.preprocessing import PolynomialFeatures

# 添加项目根目录到系统路径
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config
from pages.shared import (
    apply_global_style, render_navbar, render_footer,
    check_calibration_status, load_calibration_data,
    load_detectors, load_gaze_model,
    extract_eye_regions, preprocess_eye_image, predict_gaze
)

apply_global_style()
render_navbar()

st.markdown("""
<div class="title-wrapper">
  <h1>实时注视估计</h1>
</div>
""", unsafe_allow_html=True)

# 显示当前选择的模型类型
from pages.shared import get_current_model_type
current_model = get_current_model_type()
st.markdown(f"""
<div style="text-align: center; margin-bottom: 1rem;">
  <p>当前选择的模型: <strong>{current_model}</strong></p>
</div>
""", unsafe_allow_html=True)

# 检查是否已经完成了九点校准并加载数据
# shared.py中的check_calibration_status函数在redirect_to_calibration=True时
# 会处理未校准或数据不完整情况下的消息显示和程序停止，并返回校准数据
calibration_data = check_calibration_status(redirect_to_calibration=True)

# 此处 calibration_data 必定不为 None，且包含有效的 mapping_params，
# 因为 check_calibration_status 会在无效时调用 st.stop()。
# 因此，可以直接提取 mapping_params。
mapping_params = calibration_data.get('mapping_params')

# 创建界面元素
col1, col2 = st.columns([3, 1])

with col1:
    # 创建用于显示摄像头画面的区域
    video_placeholder = st.empty()
    # 创建用于显示注视点的区域
    gaze_visualization = st.empty()

with col2:
    st.subheader("控制面板")
    start_button = st.button("开始追踪", key="start_tracking")
    stop_button = st.button("停止追踪", key="stop_tracking")
    
    st.subheader("参数设置")
    smoothing_factor = st.slider("平滑系数", 0.0, 1.0, config.GAZE_SMOOTHING_FACTOR, 0.05)
    show_eyes = st.checkbox("显示眼部区域", value=True)
    show_face = st.checkbox("显示人脸检测", value=True)
    
    st.subheader("状态信息")
    status_text = st.empty()
    fps_text = st.empty()
    coord_text = st.empty()

# 应用映射函数预测屏幕坐标
def apply_mapping(model_point, mapping_params):
    # 创建多项式特征
    poly = PolynomialFeatures(degree=mapping_params['poly_degree'])
    model_point_poly = poly.fit_transform(np.array([model_point]))
    
    # 应用X坐标映射
    screen_x = mapping_params['x_intercept'] + np.dot(model_point_poly, mapping_params['x_coef'])
    
    # 应用Y坐标映射
    screen_y = mapping_params['y_intercept'] + np.dot(model_point_poly, mapping_params['y_coef'])
    
    # 确保坐标在0-1范围内
    screen_x = np.clip(screen_x, 0, 1)
    screen_y = np.clip(screen_y, 0, 1)
    
    return float(screen_x), float(screen_y)

# 创建注视点可视化HTML
def create_gaze_visualization(x, y, radius=15, color="red"):
    # 将归一化坐标转换为视口百分比
    left_pos = f"{x * 100}vw"
    top_pos = f"{y * 100}vh"
    
    return f"""
    <div style="position: fixed; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; z-index: 1000;">
        <div style="position: absolute; left: calc({left_pos} - {radius}px); top: calc({top_pos} - {radius}px); 
                    width: {radius*2}px; height: {radius*2}px; background-color: {color}; border-radius: 50%;
                    opacity: 0.7; box-shadow: 0 0 10px 2px rgba(255,0,0,0.5);">
        </div>
    </div>
    """

# 实时注视估计主函数
def run_gaze_tracking():
    # 加载检测器和模型
    face_detector, landmark_predictor = load_detectors()
    from pages.shared import get_current_model_type
    model_type = get_current_model_type()
    gaze_model = load_gaze_model(model_type)
    
    if face_detector is None or landmark_predictor is None or gaze_model is None:
        status_text.error("无法加载人脸检测器或注视模型")
        return
    
    # 初始化摄像头
    cap = cv2.VideoCapture(config.CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    
    if not cap.isOpened():
        status_text.error("无法打开摄像头，请检查摄像头连接")
        return
    
    # 初始化变量
    running = True
    prev_gaze = None
    fps_history = []
    frame_count = 0
    start_time = time.time()
    
    try:
        while running and not stop_button:
            # 计算FPS
            frame_count += 1
            if frame_count % 10 == 0:
                end_time = time.time()
                fps = 10 / (end_time - start_time)
                fps_history.append(fps)
                if len(fps_history) > 10:
                    fps_history.pop(0)
                avg_fps = sum(fps_history) / len(fps_history)
                fps_text.text(f"FPS: {avg_fps:.1f}")
                start_time = time.time()
            
            # 捕获图像
            ret, frame = cap.read()
            if not ret:
                status_text.warning("无法读取摄像头画面")
                continue
            
            # 注释掉下面这行代码，不再水平翻转图像
            # frame = cv2.flip(frame, 1)
            
            # 提取眼部区域
            left_eye, right_eye, face_rect, left_eye_rect, right_eye_rect = extract_eye_regions(
                frame, face_detector, landmark_predictor, return_rects=True
            )
            
            # 绘制人脸和眼部区域
            display_frame = frame.copy()
            if show_face and face_rect:
                x, y, w, h = face_rect
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            if show_eyes:
                if left_eye_rect:
                    x, y, w, h = left_eye_rect
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                if right_eye_rect:
                    x, y, w, h = right_eye_rect
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # 显示摄像头画面
            video_placeholder.image(display_frame, channels="BGR", use_container_width=True)
            
            # 如果检测到眼部，预测注视点
            if left_eye is not None and right_eye is not None:
                # 预处理眼部图像
                left_eye_tensor = preprocess_eye_image(left_eye)
                right_eye_tensor = preprocess_eye_image(right_eye)
                
                # 预测注视点
                left_gaze = predict_gaze(left_eye_tensor, gaze_model)
                right_gaze = predict_gaze(right_eye_tensor, gaze_model)
                
                if left_gaze is not None and right_gaze is not None:
                    # 取左右眼预测的平均值
                    model_point = (left_gaze + right_gaze) / 2
                    
                    # 应用映射函数
                    screen_x, screen_y = apply_mapping(model_point, mapping_params)
                    
                    # 应用平滑处理
                    if prev_gaze is not None:
                        screen_x = prev_gaze[0] * smoothing_factor + screen_x * (1 - smoothing_factor)
                        screen_y = prev_gaze[1] * smoothing_factor + screen_y * (1 - smoothing_factor)
                    
                    prev_gaze = (screen_x, screen_y)
                    
                    # 显示坐标信息
                    coord_text.text(f"注视坐标: ({screen_x:.2f}, {screen_y:.2f})")
                    
                    # 可视化注视点
                    gaze_visualization.markdown(
                        create_gaze_visualization(screen_x, screen_y),
                        unsafe_allow_html=True
                    )
                    
                    status_text.success("正在追踪")
                else:
                    status_text.warning("无法预测注视点")
            else:
                status_text.warning("未检测到眼部")
            
            # 控制帧率
            time.sleep(max(0, 1/config.FPS_TARGET - (time.time() - start_time)))
    
    except Exception as e:
        status_text.error(f"发生错误: {str(e)}")
    finally:
        # 释放资源
        cap.release()
        status_text.info("追踪已停止")

# 当点击开始按钮时启动追踪
if start_button:
    run_gaze_tracking()

# 添加返回首页按钮
st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("返回首页", use_container_width=True):
        st.markdown('<meta http-equiv="refresh" content="0;URL=\'/\'">', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
render_footer()