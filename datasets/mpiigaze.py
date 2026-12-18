import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from scipy.io import loadmat

class MPIIGaze2DDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self._load_data()

    def _load_data(self):
        participants = [p for p in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, p))]
        for pid in participants:
            person_dir = os.path.join(self.root_dir, pid)

            # 加载 Calibration/screenSize.mat 获取屏幕尺寸
            screen_path = os.path.join(person_dir, "Calibration", "screenSize.mat")
            if not os.path.exists(screen_path):
                continue
            try:
                screen_data = loadmat(screen_path)
                width = int(screen_data['width_pixel'][0][0])
                height = int(screen_data['height_pixel'][0][0])
            except Exception as e:
                print(f"Failed to load screenSize for {pid}: {e}")
                continue

            # 遍历每一天的图像
            for day in os.listdir(person_dir):
                day_dir = os.path.join(person_dir, day)
                if not os.path.isdir(day_dir):
                    continue

                anno_path = os.path.join(day_dir, "annotation.txt")
                if not os.path.exists(anno_path):
                    continue

                with open(anno_path, "r") as f:
                    annotations = f.readlines()

                for i, line in enumerate(annotations):
                    values = line.strip().split()
                    if len(values) < 26:
                        continue

                    try:
                        x, y = float(values[24]), float(values[25])
                        x /= width
                        y /= height
                        print(x,y)
                        img_name = f"{i+1:04d}.jpg"
                        img_path = os.path.join(day_dir, img_name)
                        if os.path.exists(img_path):
                            self.samples.append((img_path, (x, y)))
                    except Exception as e:
                        print(f"Error processing line {i} in {anno_path}: {e}")
                        continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, gaze_point = self.samples[idx]
        with Image.open(img_path) as img:  # 使用上下文管理器确保文件关闭
            image = img.convert('L')
            if self.transform:
                image = self.transform(image)
            else:
                image = torch.tensor(np.array(image) / 255.0, dtype=torch.float32).unsqueeze(0)

        gaze_point = torch.tensor(gaze_point, dtype=torch.float32)
        return image, gaze_point