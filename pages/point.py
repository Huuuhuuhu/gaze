import streamlit as st
import numpy as np
import time
import cv2
import dlib
import torch
import os
from PIL import Image
import sys
from pathlib import Path

# 添加项目根目录到系统路径
sys.path.append(str(Path(__file__).resolve().parent.parent))

from pages.shared import (
    apply_global_style, render_navbar, render_footer,
    save_calibration_data, load_calibration_data,
    load_detectors, load_gaze_model,
    extract_eye_regions, preprocess_eye_image, predict_gaze # 新增导入
)
import config

apply_global_style()
render_navbar()

# 标题
st.markdown("""
<div class="title-wrapper">
  <h1>九点校准</h1>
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

# 重新设计的说明文字 - 简约高级风格
st.markdown("""
<div style="text-align: center; margin: 0 auto; max-width: 600px; padding: 30px; border-radius: 8px; background-color: #f8f9fa; box-shadow: 0 2px 10px rgba(0,0,0,0.05);">
    <div style="display: flex; flex-direction: column; gap: 20px; align-items: center;">
        <div style="display: flex; align-items: center; width: 100%;">
            <div style="min-width: 40px; height: 40px; border-radius: 50%; background-color: #f0f0f0; display: flex; justify-content: center; align-items: center; font-weight: bold; color: #555;">1</div>
            <div style="text-align: center; width: 80%; padding-left: 15px;">屏幕上会依次显示9个校准点</div>
        </div>
        <div style="display: flex; align-items: center; width: 100%;">
            <div style="min-width: 40px; height: 40px; border-radius: 50%; background-color: #f0f0f0; display: flex; justify-content: center; align-items: center; font-weight: bold; color: #555;">2</div>
            <div style="text-align: center; width: 80%; padding-left: 15px;">请注视每个出现的点，每个点会显示2秒</div>
        </div>
        <div style="display: flex; align-items: center; width: 100%;">
            <div style="min-width: 40px; height: 40px; border-radius: 50%; background-color: #f0f0f0; display: flex; justify-content: center; align-items: center; font-weight: bold; color: #555;">3</div>
            <div style="text-align: center; width: 80%; padding-left: 15px;">系统会自动捕获您注视每个点时的眼部图像</div>
        </div>
        <div style="display: flex; align-items: center; width: 100%;">
            <div style="min-width: 40px; height: 40px; border-radius: 50%; background-color: #f0f0f0; display: flex; justify-content: center; align-items: center; font-weight: bold; color: #555;">4</div>
            <div style="text-align: center; width: 80%; padding-left: 15px;">完成校准后，系统将建立您的个人注视模型</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# 创建校准点显示区域 - 使用全屏区域
calibration_area = st.empty()

# 状态信息显示区域
status_area = st.empty()

# 提取眼部区域 (此函数已移至 shared.py, 删除以下定义)
# def extract_eye_regions(frame, face_detector, landmark_predictor, return_rects=False):
#     ...

# 预处理眼部图像以适应模型输入 (此函数已移至 shared.py, 删除以下定义)
# def preprocess_eye_image(eye_img, target_size=config.EYE_IMAGE_SIZE):
#     ...

# 使用模型预测注视点 (此函数已移至 shared.py, 删除以下定义)
# def predict_gaze(eye_tensor, model):
#     ...

# 计算映射函数参数（多项式回归）
def compute_mapping_function(calibration_data):
    # 提取校准点的屏幕坐标和模型预测坐标
    screen_points = np.array([point['screen_point'] for point in calibration_data])
    model_points = np.array([point['model_point'] for point in calibration_data])
    
    # 使用多项式回归拟合映射函数
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    
    # 创建多项式特征（二次多项式）
    poly = PolynomialFeatures(degree=2)
    model_points_poly = poly.fit_transform(model_points)
    
    # 拟合X坐标的映射
    reg_x = LinearRegression().fit(model_points_poly, screen_points[:, 0])
    
    # 拟合Y坐标的映射
    reg_y = LinearRegression().fit(model_points_poly, screen_points[:, 1])
    
    # 返回映射参数
    mapping_params = {
        'poly_degree': 2,
        'x_intercept': reg_x.intercept_,
        'x_coef': reg_x.coef_.tolist(),
        'y_intercept': reg_y.intercept_,
        'y_coef': reg_y.coef_.tolist()
    }
    
    return mapping_params

# 生成校准点HTML
def generate_calibration_html(point_idx, calibration_points):
    x, y = calibration_points[point_idx]
    
    # 使用绝对像素值定位，假设屏幕宽度为100vw，高度为100vh
    # 将归一化坐标(0-1)转换为视口百分比
    left_pos = f"{x * 100}vw"
    top_pos = f"{y * 100}vh"
    
    # 增加校准点大小和动画效果
    return f"""
    <div style="position: fixed; top: 0; left: 0; width: 100%; height: 100%; background-color: rgba(240, 240, 240, 0.9); z-index: 1000;">
        <div style="position: absolute; left: calc({left_pos} - 15px); top: calc({top_pos} - 15px); 
                    width: 30px; height: 30px; background-color: red; border-radius: 50%;
                    box-shadow: 0 0 15px 5px rgba(255,0,0,0.5);
                    animation: pulse{point_idx} 1s infinite alternate;">
        </div>
        <style>
            @keyframes pulse{point_idx} {{
                0% {{ transform: scale(1); box-shadow: 0 0 15px 5px rgba(255,0,0,0.5); }}
                100% {{ transform: scale(1.3); box-shadow: 0 0 20px 10px rgba(255,0,0,0.7); }}
            }}
        </style>
    </div>
    """

# 主要校准流程
def run_calibration():
    # 定义9个校准点的位置（归一化坐标）
    calibration_points = [
        (0.1, 0.1),  # 左上
        (0.5, 0.1),  # 中上
        (0.9, 0.1),  # 右上
        (0.1, 0.5),  # 左中
        (0.5, 0.5),  # 中心
        (0.9, 0.5),  # 右中
        (0.1, 0.9),  # 左下
        (0.5, 0.9),  # 中下
        (0.9, 0.9)   # 右下
    ]
    
    # 获取当前选择的模型类型
    from pages.shared import get_current_model_type
    model_type = get_current_model_type()
    
    # 加载检测器和模型
    face_detector, landmark_predictor = load_detectors()
    gaze_model = load_gaze_model(model_type)
    
    if face_detector is None or landmark_predictor is None or gaze_model is None:
        status_area.error("无法加载人脸检测器或注视模型，请确保模型文件存在")
        return
    
    # 初始化摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        status_area.error("无法打开摄像头，请检查摄像头连接")
        return
    
    # 校准数据收集
    calibration_data = []
    
    # 开始校准流程
    status_area.info("校准即将开始，请保持头部稳定并注视屏幕上的红点")
    time.sleep(2)  # 给用户准备时间
    
    for i, point in enumerate(calibration_points):
        # 显示校准点
        calibration_area.markdown(generate_calibration_html(i, calibration_points), unsafe_allow_html=True)
        status_area.info(f"请注视红点 ({i+1}/9)")
        
        # 等待用户注视
        time.sleep(1)
        
        # 为每个校准点收集多个样本
        point_samples = []
        for _ in range(config.CALIBRATION_SAMPLES_PER_POINT):
            # 捕获图像
            ret, frame = cap.read()
            if not ret:
                continue
            
            # 提取眼部区域
            left_eye, right_eye = extract_eye_regions(frame, face_detector, landmark_predictor)
            
            if left_eye is None or right_eye is None:
                continue
            
            # 预处理眼部图像
            left_eye_tensor = preprocess_eye_image(left_eye)
            right_eye_tensor = preprocess_eye_image(right_eye)
            
            # 预测注视点
            left_gaze = predict_gaze(left_eye_tensor, gaze_model)
            right_gaze = predict_gaze(right_eye_tensor, gaze_model)
            
            if left_gaze is None or right_gaze is None:
                continue
            
            # 取左右眼预测的平均值
            model_point = (left_gaze + right_gaze) / 2
            
            # 保存样本数据
            point_samples.append({
                'model_point': model_point.tolist(),
                'left_eye_prediction': left_gaze.tolist(),
                'right_eye_prediction': right_gaze.tolist()
            })
            
            # 短暂延迟以获取不同的样本
            time.sleep(0.1)
        
        # 如果收集到了样本，计算平均值并添加到校准数据中
        if point_samples:
            # 计算所有样本的平均预测点
            avg_model_point = np.mean([sample['model_point'] for sample in point_samples], axis=0)
            avg_left_eye = np.mean([sample['left_eye_prediction'] for sample in point_samples], axis=0)
            avg_right_eye = np.mean([sample['right_eye_prediction'] for sample in point_samples], axis=0)
            
            # 保存校准数据
            calibration_data.append({
                'screen_point': point,
                'model_point': avg_model_point.tolist(),
                'left_eye_prediction': avg_left_eye.tolist(),
                'right_eye_prediction': avg_right_eye.tolist(),
                'sample_count': len(point_samples)
            })
        
        # 等待一段时间再显示下一个点
        time.sleep(config.CALIBRATION_POINT_DISPLAY_TIME - 1)  # 减去前面已等待的1秒
    
    # 释放摄像头
    cap.release()
    
    # 清除校准区域
    calibration_area.empty()
    
    # 保存校准数据
    if len(calibration_data) > 0:
        # 计算映射函数
        if len(calibration_data) >= 5:  # 至少需要5个点来拟合二次多项式
            try:
                mapping_params = compute_mapping_function(calibration_data)
                # 将映射参数添加到校准数据中并保存
                calibration_data_with_mapping = {
                    'calibration_points': calibration_data,
                    'mapping_params': mapping_params,
                    'timestamp': time.time(),
                    'model_type': model_type
                }
                save_calibration_data(calibration_data_with_mapping, model_type)
                status_area.success(f"校准完成！成功收集了 {len(calibration_data)} 个校准点的数据")
            except Exception as e:
                status_area.error(f"计算映射函数时出错: {str(e)}")
                save_calibration_data(calibration_data, model_type)
        else:
            status_area.warning(f"校准点数量不足 ({len(calibration_data)}/9)，无法计算精确的映射函数")
            save_calibration_data(calibration_data, model_type)
    else:
        status_area.error("校准失败，未能收集到有效的校准数据")

# 显示校准历史记录
def show_calibration_history():
    # 获取当前选择的模型类型
    from pages.shared import get_current_model_type
    model_type = get_current_model_type()
    
    calibration_data = load_calibration_data(None, model_type)
    
    if calibration_data:
        st.markdown("### 校准历史记录")
        
        # 检查数据格式
        if isinstance(calibration_data, list):
            # 旧格式，只有校准点数据
            points_data = calibration_data
            has_mapping = False
            timestamp = None
        else:
            # 新格式，包含校准点数据和映射参数
            points_data = calibration_data.get('calibration_points', [])
            has_mapping = 'mapping_params' in calibration_data
            timestamp = calibration_data.get('timestamp')
        
        st.markdown(f"已完成校准，共收集了 **{len(points_data)}** 个校准点的数据。")
        
        # 显示当前使用的模型类型
        st.markdown(f"当前显示的校准数据对应模型: **{model_type}**")
        
        if timestamp:
            import datetime
            cal_time = datetime.datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')
            st.markdown(f"最近校准时间: **{cal_time}**")
        
        if has_mapping:
            st.markdown("✅ 已计算校准映射函数")
        else:
            st.markdown("❌ 尚未计算校准映射函数")
        
        # 可视化校准点
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        
        # 绘制屏幕点
        screen_points = np.array([point['screen_point'] for point in points_data])
        ax.scatter(screen_points[:, 0], screen_points[:, 1], color='blue', label='屏幕点')
        
        # 绘制模型预测点
        model_points = np.array([point['model_point'] for point in points_data])
        ax.scatter(model_points[:, 0], model_points[:, 1], color='red', label='模型预测点')
        
        # 连接对应点
        for i in range(len(screen_points)):
            ax.plot([screen_points[i, 0], model_points[i, 0]], 
                    [screen_points[i, 1], model_points[i, 1]], 'k--', alpha=0.3)
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('X 坐标')
        ax.set_ylabel('Y 坐标')
        ax.set_title('校准点对比')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # 添加样本数量信息（如果有）
        if 'sample_count' in points_data[0]:
            sample_counts = [point.get('sample_count', 1) for point in points_data]
            st.markdown(f"每个校准点平均采样数: **{np.mean(sample_counts):.1f}**")
        
        st.pyplot(fig)
    # 移除了 else 分支中的提示文本
    # else:
    #     st.info("尚未进行校准，请点击下方按钮开始校准。")

# 主界面
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    # 检查是否已有校准数据
    from pages.shared import get_current_model_type
    model_type = get_current_model_type()
    has_calibration = load_calibration_data(None, model_type) is not None
    
    if has_calibration:
        show_calibration_history()
    else:
        # 添加间距，仅在未校准时显示
        st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)
        
    # 开始校准按钮 - 根据校准状态显示不同文本
    button_text = "开始校准" if not has_calibration else "重新校准"
    if st.button(button_text, use_container_width=True):
        run_calibration()

# 返回首页按钮
st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("返回首页", use_container_width=True):
        st.markdown('<meta http-equiv="refresh" content="0;URL=\'/\'">', unsafe_allow_html=True)

render_footer()