import torch
from pathlib import Path
import os

# 基础目录：当前文件所在目录的父目录（即项目根目录）
BASE_DIR = Path(__file__).resolve().parent

# 数据集路径：指向 MPIIGaze 原始数据目录
DATASET_ROOT = BASE_DIR / "datasets" / "MPIIGaze" / "Data" / "Original"

# 新增：预处理后的数据集路径
PROCESSED_DATASET_ROOT = BASE_DIR / "datasets" / "MPIIGaze_processed"
os.makedirs(PROCESSED_DATASET_ROOT, exist_ok=True) # 确保目录存在

# 模型配置
MODEL_CONFIGS = {
    'simple_cnn': {
        'name': 'SimpleGazeCNN',
        'save_path': BASE_DIR / "models" / "simple_cnn.pth",
        'input_size': (360, 640),
        'description': '基础CNN模型，使用全脸图像'
    },
    'single_eye_cnn': {
        'name': 'SingleEyeGazeCNN',
        'save_path': BASE_DIR / "models" / "single_eye_cnn.pth",
        'input_size': (36, 60),
        'description': '单眼CNN模型，仅使用眼部图像'
    },
    'mobilevit_eye': {
        'name': 'MobileViTEyeGaze',
        'save_path': BASE_DIR / "models" / "mobilevit_eye.pth",
        'input_size': (36, 60),
        'description': '基于MobileViT-XXS的轻量级注视模型，仅使用眼部图像'
    },
}

# 默认使用的模型类型
DEFAULT_MODEL_TYPE = 'single_eye_cnn'

# 获取模型保存路径的函数
def get_model_save_path(model_type=DEFAULT_MODEL_TYPE):
    return MODEL_CONFIGS[model_type]['save_path']

# 获取模型输入尺寸的函数
def get_model_input_size(model_type=DEFAULT_MODEL_TYPE):
    return MODEL_CONFIGS[model_type]['input_size']

# 人脸特征点检测模型路径
FACE_LANDMARK_MODEL_PATH = BASE_DIR / "models" / "shape_predictor_68_face_landmarks.dat"

# 校准数据保存目录
CALIBRATION_DATA_DIR = BASE_DIR / "calibration_data"
os.makedirs(CALIBRATION_DATA_DIR, exist_ok=True)

# 训练结果保存目录
RESULTS_BASE_DIR = BASE_DIR / "results"
os.makedirs(RESULTS_BASE_DIR, exist_ok=True)
SINGLE_EYE_RESULTS_DIR = RESULTS_BASE_DIR / "single_eye"
os.makedirs(SINGLE_EYE_RESULTS_DIR, exist_ok=True)
MOBILEVIT_RESULTS_DIR = RESULTS_BASE_DIR / "mobilevit"
os.makedirs(MOBILEVIT_RESULTS_DIR, exist_ok=True)
SIMPLE_CNN_RESULTS_DIR = RESULTS_BASE_DIR / "simple_cnn"
os.makedirs(SIMPLE_CNN_RESULTS_DIR, exist_ok=True)


# 眼部图像预处理参数
EYE_IMAGE_SIZE = (36, 60)  # 眼部图像调整大小
EYE_RECT_EXPANSION_FACTOR = 1.5  # 眼部区域扩展因子

# 校准点配置
CALIBRATION_POINTS_COUNT = 9  # 校准点数量
CALIBRATION_POINT_DISPLAY_TIME = 3  # 每个校准点显示时间（秒）
CALIBRATION_POINT_RADIUS = 10  # 校准点半径（像素）
CALIBRATION_POINT_COLOR = (255, 0, 0)  # 校准点颜色 (BGR)
CALIBRATION_SAMPLES_PER_POINT = 10  # 每个校准点采集的样本数

# 实时估计参数
GAZE_SMOOTHING_FACTOR = 0.7  # 视线平滑因子 (0-1)，值越大平滑效果越强
CAMERA_ID = 0  # 摄像头ID，通常内置摄像头为0
FRAME_WIDTH = 640  # 摄像头捕获宽度
FRAME_HEIGHT = 480  # 摄像头捕获高度
FPS_TARGET = 30  # 目标帧率

# 超参数配置 (训练通用参数)
BATCH_SIZE = 1          # 批次大小
NUM_EPOCHS = 50         # 训练轮数
LEARNING_RATE = 5e-5    # 学习率
DATALOADER_NUM_WORKERS = 8 # DataLoader的num_workers
TEST_SPLIT_RATIO = 0.2   # 测试集划分比例

# 设备选择：优先使用 GPU（CUDA），否则 CPU
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'