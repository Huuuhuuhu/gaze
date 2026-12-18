import streamlit as st
import os
import sys
from pathlib import Path
import json
import dlib
import torch
import cv2  # 新增导入
import numpy as np  # 新增导入
from PIL import Image  # 新增导入

# 添加项目根目录到系统路径
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config

# 全局变量，用于存储当前选择的模型类型
CURRENT_MODEL_TYPE = config.DEFAULT_MODEL_TYPE

# 获取当前选择的模型类型
def get_current_model_type():
    global CURRENT_MODEL_TYPE
    return CURRENT_MODEL_TYPE

# 设置当前选择的模型类型
def set_current_model_type(model_type):
    global CURRENT_MODEL_TYPE
    CURRENT_MODEL_TYPE = model_type

def apply_global_style():
    st.markdown("""
    <style>
      header[data-testid="stHeader"],
      div[data-testid="stToolbar"],
      div[data-testid="stLoadingIndicator"],
      footer {
        display: none !important;
      }

      html, body, .stApp {
        font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Ubuntu, Cantarell, "Noto Sans", sans-serif;
        background-color: #f7f7f8;
        color: #2D333A;
      }

      .navbar {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 60px;
        background: #fff;
        display: flex;
        align-items: center;
        padding: 0 2rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        z-index: 1000;
      }

      .logo-container {
        display: flex;
        align-items: center;
        height: 100%;
      }

      .logo {
        display: flex;
        align-items: center;
        font-size: 1.25rem;
        font-weight: 600;
        color: #202123;
        line-height: 1;
        margin: 0;
      }

      .logo-icon {
        font-size: 1.4rem;
        margin-right: 0.5rem;
        line-height: 1;
        vertical-align: middle;
      }

      .subtitle {
        display: flex;
        align-items: center;
        color: #6e6e80;
        font-size: 1rem;
        font-weight: normal;
        margin-left: 1rem;
        height: 100%;
        line-height: 1;
      }

      .content-spacer {
        height: 80px;
      }

      .main-container {
        max-width: 800px;
        margin: 0 auto;
        padding: 1.5rem;
        display: flex;
        flex-direction: column;
        align-items: center;
      }

      .title-wrapper {
        width: 100%;
        display: flex;
        justify-content: center;
        margin: 2rem 0;
      }

      .title-wrapper h1 {
        font-size: 2.75rem;
        font-weight: 600;
        color: #202123;
        margin: 0;
        white-space: nowrap;
      }

      .button-card {
        background: #fff;
        border-radius: 0.75rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05), 0 1px 3px rgba(0,0,0,0.1);
        padding: 1.5rem;
        margin-bottom: 2rem;
        width: 100%;
        box-sizing: border-box;
        display: flex;
        justify-content: center;
      }

      .button-container {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
      }

      .custom-button {
        background-color: #f9f9f9;
        color: #202123;
        border: 1px solid #e5e5e5;
        border-radius: 0.5rem;
        padding: 0.75rem 1.25rem;
        font-size: 0.9rem;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.15s ease;
        min-width: 150px;
      }

      .custom-button:hover {
        background-color: #f1f1f1;
        border-color: #d9d9e3;
      }

      .button-icon {
        margin-right: 0.5rem;
        font-size: 1.1rem;
      }

      .footer {
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        height: 60px;
        background: #f7f7f8;
        display: flex;
        justify-content: center;
        align-items: center;
        color: #6e6e80;
        font-size: 0.9rem;
        border-top: 1px solid #e5e5e6;
        z-index: 1000;
      }

      .footer-spacer {
        height: 80px;
      }

      @media (max-width: 640px) {
        .button-container {
          flex-direction: column;
          gap: 0.75rem;
        }
        .custom-button {
          width: 100%;
        }
      }
    </style>
    """, unsafe_allow_html=True)

def render_navbar():
    st.markdown("""
    <div class="navbar">
      <div class="logo-container">
        <div class="logo">
          <span class="logo-icon">👁️</span>GazeEstimate
        </div>
        <div class="subtitle">屏幕注视点估计系统</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def render_footer():
    st.markdown('<div class="footer-spacer"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="footer">
      基于眼部RGB图像的端到端深度学习模型，结合Streamlit构建Web系统。
    </div>
    """, unsafe_allow_html=True)

# 保存校准数据
def save_calibration_data(calibration_data, model_type=None):
    """
    保存校准数据
    
    参数:
        calibration_data: 校准数据
        model_type: 模型类型，如果为None则使用默认模型类型
    """
    if model_type is None:
        model_type = config.DEFAULT_MODEL_TYPE
        
    # 构建文件路径
    file_path = config.CALIBRATION_DATA_DIR / f"user_{model_type}_calibration.json"
    
    # 确保目录存在
    os.makedirs(config.CALIBRATION_DATA_DIR, exist_ok=True)
    
    # 保存数据
    with open(file_path, 'w') as f:
        json.dump(calibration_data, f)

# 加载校准数据
def load_calibration_data(username=None, model_type=None):
    """
    加载校准数据
    
    参数:
        username: 用户名
        model_type: 模型类型，如果为None则使用默认模型类型
    
    返回:
        dict: 校准数据，如果文件不存在则返回None
    """
    if model_type is None:
        model_type = config.DEFAULT_MODEL_TYPE
        
    # 构建文件路径
    file_path = config.CALIBRATION_DATA_DIR / f"user_{model_type}_calibration.json"
    
    if not os.path.exists(file_path):
        return None
    
    with open(file_path, 'r') as f:
        return json.load(f)

# 加载人脸检测器和眼部特征点检测器
@st.cache_resource
def load_detectors():
    # 加载dlib的人脸检测器
    face_detector = dlib.get_frontal_face_detector()
    # 加载特征点检测器
    if not os.path.exists(config.FACE_LANDMARK_MODEL_PATH):
        return None, None
    landmark_predictor = dlib.shape_predictor(str(config.FACE_LANDMARK_MODEL_PATH))
    return face_detector, landmark_predictor

# 加载注视点估计模型
# 加载注视点估计模型
@st.cache_resource
def load_gaze_model(model_type=None):
    """
    加载注视估计模型
    
    参数:
        model_type: 模型类型，如果为None则使用当前选择的模型类型
    
    返回:
        加载好的模型，如果加载失败则返回None
    """
    if model_type is None:
        model_type = get_current_model_type()
    
    try:
        model_path = config.get_model_save_path(model_type)
        
        if model_type == 'simple_cnn':
            from models.simple_cnn import SimpleGazeCNN
            model = SimpleGazeCNN()
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        elif model_type == 'single_eye_cnn':
            from models.single_eye_cnn import SingleEyeGazeCNN
            model = SingleEyeGazeCNN(input_size=config.EYE_IMAGE_SIZE)
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        elif model_type == 'mobilevit_eye':
            from models.mobilevit_eye import MobileViTEyeGaze
            model = MobileViTEyeGaze(input_size=config.EYE_IMAGE_SIZE)
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        else:
            st.error(f"未知的模型类型: {model_type}")
            return None
        
        model.eval()
        # 将模型移动到与配置中相同的设备上
        model = model.to(config.DEVICE)
        return model
    except Exception as e:
        st.error(f"加载模型失败: {str(e)}")
        return None

# 提取眼部区域
def extract_eye_regions(frame, face_detector, landmark_predictor, return_rects=False):
    # 转换为灰度图
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 检测人脸
    faces = face_detector(gray)
    if len(faces) == 0:
        return (None, None, None, None, None) if return_rects else (None, None)
    
    # 获取第一个检测到的人脸
    face = faces[0]
    face_rect = (face.left(), face.top(), face.width(), face.height())
    
    # 检测特征点
    landmarks = landmark_predictor(gray, face)
    
    # 提取左眼和右眼的特征点索引
    left_eye_indices = list(range(36, 42))
    right_eye_indices = list(range(42, 48))
    
    # 获取左眼和右眼的坐标
    left_eye_coords = [(landmarks.part(i).x, landmarks.part(i).y) for i in left_eye_indices]
    right_eye_coords = [(landmarks.part(i).x, landmarks.part(i).y) for i in right_eye_indices]
    
    # 计算左眼和右眼的边界框
    left_eye_rect = cv2.boundingRect(np.array(left_eye_coords))
    right_eye_rect = cv2.boundingRect(np.array(right_eye_coords))
    
    # 扩大边界框以包含更多上下文
    def expand_rect(rect, expansion_factor=config.EYE_RECT_EXPANSION_FACTOR):
        x, y, w, h = rect
        center_x, center_y = x + w // 2, y + h // 2
        new_w = int(w * expansion_factor)
        new_h = int(h * expansion_factor)
        new_x = max(0, center_x - new_w // 2)
        new_y = max(0, center_y - new_h // 2)
        return (new_x, new_y, new_w, new_h)
    
    left_eye_rect = expand_rect(left_eye_rect)
    right_eye_rect = expand_rect(right_eye_rect)
    
    # 提取左眼和右眼区域
    x, y, w, h = left_eye_rect
    left_eye = frame[y:y+h, x:x+w]
    
    x, y, w, h = right_eye_rect
    right_eye = frame[y:y+h, x:x+w]
    
    if return_rects:
        return left_eye, right_eye, face_rect, left_eye_rect, right_eye_rect
    else:
        return left_eye, right_eye

# 预处理眼部图像以适应模型输入
def preprocess_eye_image(eye_img, target_size=config.EYE_IMAGE_SIZE):
    if eye_img is None or eye_img.size == 0:
        return None
    
    # 转换为PIL图像
    eye_img_pil = Image.fromarray(cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB))
    
    # 转换为灰度图
    eye_img_pil = eye_img_pil.convert('L')
    
    # 调整大小
    eye_img_resized = eye_img_pil.resize(target_size)
    
    # 转换为张量
    eye_tensor = torch.from_numpy(np.array(eye_img_resized)).float()
    
    # 添加通道维度
    eye_tensor = eye_tensor.unsqueeze(0)
    
    # 归一化
    eye_tensor = eye_tensor / 255.0
    
    # 添加批次维度
    eye_tensor = eye_tensor.unsqueeze(0)
    
    return eye_tensor.to(config.DEVICE)

# 使用模型预测注视点
def predict_gaze(eye_tensor, model):
    if eye_tensor is None:
        return None
    
    with torch.no_grad():
        gaze_point = model(eye_tensor).cpu().numpy()[0]
    
    return gaze_point

def check_calibration_status(model_type=None, redirect_to_calibration=True):
    """
    检查是否已经完成校准，并验证校准数据的完整性。
    如果校准数据有效，则返回校准数据。
    如果校准无效或数据不完整，并且 redirect_to_calibration is True, 则显示错误并停止程序。
    如果 redirect_to_calibration is False，则返回 None。
    
    参数:
        model_type: 模型类型
        redirect_to_calibration: 如果未校准或数据不完整，是否重定向到校准页面
        
    返回:
        dict or None: 校准数据字典，如果有效；否则为None（仅当redirect_to_calibration为False时）。
    """
    if model_type is None:
        model_type = get_current_model_type()
        
    calibration_data = load_calibration_data(model_type=model_type)
    
    # 检查校准数据是否存在
    if calibration_data is None:
        if redirect_to_calibration:
            st.warning("请先完成九点校准。")
            st.markdown(f"""
            <div style="text-align: center; margin-top: 20px;">
                <a href="/point" target="_self">
                    <button style="background-color: #4CAF50; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer;">
                        前往校准页面
                    </button>
                </a>
            </div>
            """, unsafe_allow_html=True)
            st.stop()
        return None
        
    # 检查校准数据是否包含映射参数
    mapping_params = calibration_data.get('mapping_params')
    if mapping_params is None:
        if redirect_to_calibration:
            st.error("校准数据不完整（缺少映射参数），请重新进行校准。")
            st.markdown(f"""
            <div style="text-align: center; margin-top: 20px;">
                <a href="/point" target="_self">
                    <button style="background-color: #4CAF50; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer;">
                        前往校准页面
                    </button>
                </a>
            </div>
            """, unsafe_allow_html=True)
            st.stop()
        return None
        
    return calibration_data