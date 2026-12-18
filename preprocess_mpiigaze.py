import os
import numpy as np
import cv2
from PIL import Image
from scipy.io import loadmat
from pathlib import Path
from tqdm import tqdm
import shutil

import config # 从项目根目录导入

def _extract_eyes_with_opencv(image):
    """
    使用OpenCV的Haar级联分类器从图像中提取左右眼区域
    
    Args:
        image: 输入的图像
        
    Returns:
        left_eye_img: 左眼图像
        right_eye_img: 右眼图像
    """
    # 转换为灰度图
    if len(image.shape) == 3:  # 如果是彩色图像
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:  # 如果已经是灰度图像
        gray = image
    
    # 加载眼睛检测器
    eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
    if not os.path.exists(eye_cascade_path):
        raise FileNotFoundError(f"OpenCV eye cascade not found at {eye_cascade_path}")
    
    eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
    
    # 检测眼睛
    eyes = eye_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(20, 20)
    )
    
    # 如果检测到的眼睛少于2个，使用备选方法
    if len(eyes) < 2:
        return _extract_eyes_with_image_processing(image)
    
    # 按x坐标排序眼睛位置
    eyes = sorted(eyes, key=lambda x: x[0])
    
    # 提取左眼和右眼
    left_eye_rect = eyes[0]  # 图像左侧的眼睛（实际上是右眼）
    right_eye_rect = eyes[1]  # 图像右侧的眼睛（实际上是左眼）
    
    # 扩大眼睛区域
    def expand_rect(rect, expansion_factor=config.EYE_RECT_EXPANSION_FACTOR, image_shape=image.shape):
        x, y, w, h = rect
        center_x, center_y = x + w // 2, y + h // 2
        new_w = int(w * expansion_factor)
        new_h = int(h * expansion_factor)
        new_x = max(0, center_x - new_w // 2)
        new_y = max(0, center_y - new_h // 2)
        
        # 确保不超出图像边界
        new_w = min(new_w, image_shape[1] - new_x)
        new_h = min(new_h, image_shape[0] - new_y)
        
        return (new_x, new_y, new_w, new_h)
    
    left_eye_rect_expanded = expand_rect(left_eye_rect)
    right_eye_rect_expanded = expand_rect(right_eye_rect)
    
    # 裁剪眼睛区域
    x, y, w, h = left_eye_rect_expanded
    left_eye_img = image[y:y+h, x:x+w]
    
    x, y, w, h = right_eye_rect_expanded
    right_eye_img = image[y:y+h, x:x+w]
    
    return left_eye_img, right_eye_img

def _extract_eyes_with_image_processing(image):
    """
    使用图像处理技术从图像中提取左右眼区域
    当Haar级联分类器失败时使用此方法
    
    Args:
        image: 输入的图像
        
    Returns:
        left_eye_img: 左眼图像
        right_eye_img: 右眼图像
    """
    # 转换为灰度图
    if len(image.shape) == 3:  # 如果是彩色图像
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:  # 如果已经是灰度图像
        gray = image
    
    # 使用阈值处理突出眼睛区域（眼睛通常是图像中较暗的部分）
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    
    # 使用形态学操作清理图像
    kernel = np.ones((5, 5), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # 找到轮廓
    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 如果没有找到足够的轮廓，回退到简单的水平分割
    if len(contours) < 2:
        return _extract_eyes_with_horizontal_split(image)
    
    # 按面积排序轮廓，取最大的两个
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
    
    # 按x坐标排序这两个轮廓
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])
    
    # 提取左眼和右眼区域
    left_x, left_y, left_w, left_h = cv2.boundingRect(contours[0])
    right_x, right_y, right_w, right_h = cv2.boundingRect(contours[1])
    
    # 扩大眼睛区域
    expansion_factor = config.EYE_RECT_EXPANSION_FACTOR
    
    # 左眼
    left_center_x = left_x + left_w // 2
    left_center_y = left_y + left_h // 2
    left_new_w = int(left_w * expansion_factor)
    left_new_h = int(left_h * expansion_factor)
    left_new_x = max(0, left_center_x - left_new_w // 2)
    left_new_y = max(0, left_center_y - left_new_h // 2)
    
    # 确保不超出图像边界
    left_new_w = min(left_new_w, image.shape[1] - left_new_x)
    left_new_h = min(left_new_h, image.shape[0] - left_new_y)
    
    # 右眼
    right_center_x = right_x + right_w // 2
    right_center_y = right_y + right_h // 2
    right_new_w = int(right_w * expansion_factor)
    right_new_h = int(right_h * expansion_factor)
    right_new_x = max(0, right_center_x - right_new_w // 2)
    right_new_y = max(0, right_center_y - right_new_h // 2)
    
    # 确保不超出图像边界
    right_new_w = min(right_new_w, image.shape[1] - right_new_x)
    right_new_h = min(right_new_h, image.shape[0] - right_new_y)
    
    # 裁剪眼睛区域
    left_eye_img = image[left_new_y:left_new_y+left_new_h, left_new_x:left_new_x+left_new_w]
    right_eye_img = image[right_new_y:right_new_y+right_new_h, right_new_x:right_new_x+right_new_w]
    
    return left_eye_img, right_eye_img

def _extract_eyes_with_horizontal_split(image):
    """
    通过水平分割图像提取左右眼区域
    当其他方法都失败时使用此方法
    
    Args:
        image: 输入的图像
        
    Returns:
        left_eye_img: 左眼图像
        right_eye_img: 右眼图像
    """
    # 获取图像宽度和高度
    height, width = image.shape[:2]
    
    # 计算中点
    mid_x = width // 2
    
    # 分割图像为左右两部分
    left_half = image[:, :mid_x]
    right_half = image[:, mid_x:]
    
    return left_half, right_half

def preprocess_dataset():
    print(f"原始数据集路径: {config.DATASET_ROOT}")
    print(f"处理后数据集路径: {config.PROCESSED_DATASET_ROOT}")

    if os.path.exists(config.PROCESSED_DATASET_ROOT):
        print(f"处理后数据集目录 {config.PROCESSED_DATASET_ROOT} 已存在，正在清空...")
        shutil.rmtree(config.PROCESSED_DATASET_ROOT)
    os.makedirs(config.PROCESSED_DATASET_ROOT, exist_ok=True)

    participants = [p for p in os.listdir(config.DATASET_ROOT) if os.path.isdir(os.path.join(config.DATASET_ROOT, p)) and p.startswith('p')]
    
    for pid in tqdm(participants, desc="处理参与者数据"):
        person_dir_orig = os.path.join(config.DATASET_ROOT, pid)
        person_dir_proc = os.path.join(config.PROCESSED_DATASET_ROOT, pid)
        os.makedirs(person_dir_proc, exist_ok=True)

        screen_path = os.path.join(person_dir_orig, "Calibration", "screenSize.mat")
        if not os.path.exists(screen_path):
            print(f"跳过 {pid}: 未找到 screenSize.mat")
            continue
        try:
            screen_data = loadmat(screen_path)
            screen_width = int(screen_data['width_pixel'][0][0])
            screen_height = int(screen_data['height_pixel'][0][0])
        except Exception as e:
            print(f"加载 {pid} 的 screenSize 失败: {e}. 跳过。")
            continue

        days = [d for d in os.listdir(person_dir_orig) if os.path.isdir(os.path.join(person_dir_orig, d)) and d.startswith('day')]
        
        # 按照天数排序
        days.sort(key=lambda x: int(x[3:]) if x[3:].isdigit() else float('inf'))
        
        # 只取前十天
        days = days[:10] if len(days) > 10 else days
        print(f"{pid} 处理天数: {len(days)}")
        
        for day in tqdm(days, desc=f"处理 {pid}", leave=False):
            day_dir_orig = os.path.join(person_dir_orig, day)
            day_dir_proc = os.path.join(person_dir_proc, day)
            os.makedirs(day_dir_proc, exist_ok=True)

            anno_path = os.path.join(day_dir_orig, "annotation.txt")
            if not os.path.exists(anno_path):
                print(f"跳过 {pid}/{day}: 未找到 annotation.txt")
                continue

            with open(anno_path, "r") as f:
                annotations = f.readlines()

            for i, line in enumerate(annotations):
                values = line.strip().split()
                if len(values) < 26:
                    continue

                try:
                    gaze_x_norm = float(values[24]) / screen_width
                    gaze_y_norm = float(values[25]) / screen_height
                    gaze_point = np.array([gaze_x_norm, gaze_y_norm], dtype=np.float32)
                    
                    img_name_orig = f"{i+1:04d}.jpg"
                    img_path_orig = os.path.join(day_dir_orig, img_name_orig)

                    if not os.path.exists(img_path_orig):
                        continue
                    
                    original_image = np.array(Image.open(img_path_orig).convert('RGB'))
                    
                    # 使用OpenCV方法提取眼睛区域
                    left_eye, right_eye = _extract_eyes_with_opencv(original_image)
                    
                    eye_data_to_save = []
                    if left_eye is not None and left_eye.size > 0:
                        eye_data_to_save.append({'img': left_eye, 'type': 'left'})
                    if right_eye is not None and right_eye.size > 0:
                        eye_data_to_save.append({'img': right_eye, 'type': 'right'})

                    for eye_data in eye_data_to_save:
                        eye_img = eye_data['img']
                        eye_type = eye_data['type']
                        
                        # 调整大小
                        eye_img_resized = cv2.resize(eye_img, config.EYE_IMAGE_SIZE) # (width, height)
                        # 转换为灰度图
                        if len(eye_img_resized.shape) == 3:  # 如果是彩色图像
                            eye_img_gray = cv2.cvtColor(eye_img_resized, cv2.COLOR_RGB2GRAY)
                        else:  # 如果已经是灰度图像
                            eye_img_gray = eye_img_resized
                        
                        # 保存处理后的图像和视线数据
                        base_filename = f"{i+1:04d}_{eye_type}"
                        img_save_path = os.path.join(day_dir_proc, f"{base_filename}.png")
                        gaze_save_path = os.path.join(day_dir_proc, f"{base_filename}_gaze.npy")
                        
                        cv2.imwrite(img_save_path, eye_img_gray)
                        np.save(gaze_save_path, gaze_point)
                        
                except Exception as e:
                    print(f"处理 {pid}/{day} 中的图像 {i+1} 时出错: {e}")
                    continue
    print("预处理完成。")

if __name__ == "__main__":
    preprocess_dataset()