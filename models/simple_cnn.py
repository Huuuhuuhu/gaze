import torch.nn as nn

class SimpleGazeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),  # 输入 [B, 1, 360, 640] → 输出 [B, 32, 360, 640]
            nn.ReLU(),
            nn.MaxPool2d(2),  # 输出 [B, 32, 180, 320]（尺寸减半）

            nn.Conv2d(32, 64, 3, padding=1),  # 输入 [B, 32, 180, 320] → 输出 [B, 64, 180, 320]
            nn.ReLU(),
            nn.MaxPool2d(2),  # 输出 [B, 64, 90, 160]（尺寸再次减半）
        )
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化，输出 [B, 64, 1, 1]
            nn.Flatten(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x