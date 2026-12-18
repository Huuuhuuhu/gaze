import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
# from scipy.io import loadmat # 不再需要
# import cv2 # 不再需要
# import dlib # 不再需要
from pathlib import Path
import random
import config

class MPIIGazeSingleEyeDataset(Dataset):
    def __init__(self, root_dir, transform=None, test_split=0.2, is_test=False, seed=42):
        """
        MPIIGaze数据集的单眼版本 - 从预处理数据加载
        
        参数:
            root_dir (str): 预处理数据集的根目录 (e.g., config.PROCESSED_DATASET_ROOT)
            transform: 图像变换 (通常只是 ToTensor)
            test_split (float): 测试集比例
            is_test (bool): 是否为测试集
            seed (int): 随机种子，用于划分训练集和测试集
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.test_split = test_split
        self.is_test = is_test
        self.samples = []
        
        random.seed(seed)
        
        self._load_data()
        
        random.shuffle(self.samples)
        split_idx = int(len(self.samples) * (1 - test_split))
        
        if is_test:
            self.samples = self.samples[split_idx:]
        else:
            self.samples = self.samples[:split_idx]
            
    def _load_data(self):
        participants = [p for p in os.listdir(self.root_dir) if os.path.isdir(self.root_dir / p) and p.startswith('p')]
        for pid_path in participants:
            person_dir = self.root_dir / pid_path
            days = [d for d in os.listdir(person_dir) if os.path.isdir(person_dir / d) and d.startswith('day')]
            for day_path in days:
                day_dir = person_dir / day_path
                
                # 查找所有预处理的眼部图像 (.png)
                for item in os.listdir(day_dir):
                    if item.endswith(".png") and ("_left.png" in item or "_right.png" in item):
                        img_path = day_dir / item
                        gaze_filename = item.replace(".png", "_gaze.npy")
                        gaze_path = day_dir / gaze_filename
                        
                        if os.path.exists(gaze_path):
                            self.samples.append((str(img_path), str(gaze_path)))
                        # else:
                        #     print(f"Warning: Gaze file not found for {img_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, gaze_path = self.samples[idx]
        
        # 加载预处理的眼部图像 (已经是灰度图并调整过大小)
        eye_img = Image.open(img_path) # PIL Image, L mode (grayscale)
        
        # 加载视线数据
        gaze_point = np.load(gaze_path)
        gaze_point = torch.tensor(gaze_point, dtype=torch.float32)
        
        if self.transform:
            eye_img = self.transform(eye_img)
        else:
            # 如果没有transform，默认转换为tensor并归一化
            # PIL Image (L mode) to numpy array, then to tensor
            eye_img_np = np.array(eye_img)
            if eye_img_np.ndim == 2: # (H, W)
                eye_img_np = eye_img_np[:, :, np.newaxis] # (H, W, 1)
            eye_img_np = eye_img_np.transpose((2, 0, 1)) # (1, H, W)
            eye_img = torch.tensor(eye_img_np / 255.0, dtype=torch.float32)

        return eye_img, gaze_point

    # _extract_eye_regions 方法不再需要，已移除