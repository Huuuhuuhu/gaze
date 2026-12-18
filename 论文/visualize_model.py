import torch
from torchview import draw_graph
from models.simple_cnn import SimpleGazeCNN

# 创建模型实例
model = SimpleGazeCNN()

# 创建一个示例输入张量
x = torch.randn(1, 1, 360, 640)  # [B, C, H, W]

# 绘制模型图
model_graph = draw_graph(
    model,
    input_size=x.shape,
    expand_nested=True,
    save_graph=True,
    filename="SimpleGazeCNN",
    directory=".",
)