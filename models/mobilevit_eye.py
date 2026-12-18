import torch
from torch import nn
from models.MobileViT import mobilevit_xxs

class MobileViTEyeGaze(nn.Module):
    def __init__(self, input_size=(36, 60), num_output=2):
        """
        基于MobileViT-XXS的眼部注视估计模型
        
        参数:
            input_size: 输入图像尺寸 (高度, 宽度)
            num_output: 输出维度 (通常为2，表示x和y坐标)
        """
        super(MobileViTEyeGaze, self).__init__()
        
        # 获取基础MobileViT-XXS模型
        # 注意：原始MobileViT模型期望输入尺寸为224x224，我们需要调整
        self.base_model = mobilevit_xxs()
        
        # 修改第一层卷积以接受灰度图像输入 (1通道)
        self.base_model.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.SiLU()
        )
        
        # 计算特征图大小
        h, w = input_size
        feature_size = h // 32, w // 32  # MobileViT总下采样率为32
        
        # 调整池化层以匹配输入尺寸
        self.base_model.pool = nn.AdaptiveAvgPool2d(1)
        
        # 替换最后的全连接层
        in_features = 320  # MobileViT-XXS的最后一层通道数
        self.base_model.fc = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_output),
            nn.Sigmoid()  # 使用Sigmoid确保输出在[0,1]范围内，适合归一化坐标
        )
    
    def forward(self, x):
        return self.base_model(x)