import torch
from torch import nn

class SingleEyeGazeCNN(nn.Module):
    def __init__(self, input_size=(36, 60)):
        """
        单眼注视点估计CNN模型
        
        参数:
            input_size (tuple): 输入图像的大小 (宽, 高)
        """
        super().__init__()
        
        # 计算全连接层的输入特征数
        # 第一个卷积层后的特征图大小: (input_size[0] - 2) / 2, (input_size[1] - 2) / 2
        # 第二个卷积层后的特征图大小: (input_size[0] - 2) / 2 - 2) / 2, (input_size[1] - 2) / 2 - 2) / 2
        conv1_output_w = (input_size[0] - 2) // 2
        conv1_output_h = (input_size[1] - 2) // 2
        conv2_output_w = (conv1_output_w - 2) // 2
        conv2_output_h = (conv1_output_h - 2) // 2
        fc_input_features = 64 * conv2_output_w * conv2_output_h
        
        # 两个卷积层
        self.conv_layers = nn.Sequential(
            # 第一个卷积层
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=0),  # 输入: [B, 1, H, W], 输出: [B, 32, H-2, W-2]
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 输出: [B, 32, (H-2)/2, (W-2)/2]
            
            # 第二个卷积层
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0),  # 输出: [B, 64, (H-2)/2-2, (W-2)/2-2]
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 输出: [B, 64, ((H-2)/2-2)/2, ((W-2)/2-2)/2]
        )
        
        # 全连接层
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fc_input_features, 256),
            nn.ReLU(),
            nn.Linear(256, 2)  # 输出注视点坐标 (x, y)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x