#BATCH_SIZE = 16          # 批次大小
#NUM_EPOCHS = 50         # 训练轮数
#LEARNING_RATE = 5e-5    # 学习率
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from torch.amp import GradScaler, autocast
import numpy as np
# 在导入 matplotlib.pyplot 之前设置后端
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from pathlib import Path
import random
import os
import time  # 新增：用于时间跟踪
import json  # 新增：用于保存训练指标

# 删除诊断信息输出代码

import config
# 导入配置和模型
from config import *
# 删除诊断信息输出代码

from models.single_eye_cnn import SingleEyeGazeCNN
from datasets.mpiigaze_single_eye import MPIIGazeSingleEyeDataset

# 设置随机种子，确保结果可复现
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 计算欧几里得距离
def euclidean_distance(y_true, y_pred):
    return torch.sqrt(torch.sum((y_true - y_pred) ** 2, dim=1))

# 计算角度误差（以度为单位）
def angular_error(y_true, y_pred):
    # 将归一化坐标转换为方向向量
    # 假设屏幕中心为原点，归一化坐标范围为[0,1]
    # 将归一化坐标转换为[-0.5, 0.5]范围
    y_true_centered = y_true - 0.5
    y_pred_centered = y_pred - 0.5
    
    # 创建3D方向向量 (x, y, -1)，其中z=-1表示向屏幕内部的方向
    v1 = torch.cat([y_true_centered, -torch.ones(y_true_centered.shape[0], 1).to(y_true.device)], dim=1)
    v2 = torch.cat([y_pred_centered, -torch.ones(y_pred_centered.shape[0], 1).to(y_pred.device)], dim=1)
    
    # 归一化向量
    v1_norm = torch.norm(v1, dim=1, keepdim=True)
    v2_norm = torch.norm(v2, dim=1, keepdim=True)
    v1 = v1 / v1_norm
    v2 = v2 / v2_norm
    
    # 计算点积
    dot_product = torch.sum(v1 * v2, dim=1)
    
    # 确保点积在[-1, 1]范围内，避免数值误差
    dot_product = torch.clamp(dot_product, -1.0, 1.0)
    
    # 计算角度（弧度）并转换为度
    angle_rad = torch.acos(dot_product)
    angle_deg = angle_rad * 180.0 / np.pi
    
    return angle_deg

# 评估函数
def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss = 0.0
    total_euclidean = 0.0
    total_angular = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 计算欧几里得距离
            euclidean = euclidean_distance(labels, outputs).mean().item()
            
            # 计算角度误差
            angular = angular_error(labels, outputs).mean().item()
            
            total_loss += loss.item() * images.size(0)
            total_euclidean += euclidean * images.size(0)
            total_angular += angular * images.size(0)
            
            all_preds.extend(outputs.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader.dataset)
    avg_euclidean = total_euclidean / len(dataloader.dataset)
    avg_angular = total_angular / len(dataloader.dataset)
    
    return avg_loss, avg_euclidean, avg_angular, np.array(all_preds), np.array(all_targets)

# 可视化预测结果
def visualize_predictions(preds, targets, epoch, save_dir):
    os.makedirs(save_dir, exist_ok=True) # 确保目录存在
    plt.figure(figsize=(10, 10))
    plt.scatter(targets[:, 0], targets[:, 1], c='blue', label='Ground Truth', alpha=0.5)
    plt.scatter(preds[:, 0], preds[:, 1], c='red', label='Predictions', alpha=0.5)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel('Normalized X')
    plt.ylabel('Normalized Y')
    plt.title(f'Gaze Predictions vs Ground Truth (Epoch {epoch}) - SingleEyeCNN')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, f'predictions_epoch_{epoch}.png'))
    plt.close()

def train():
    # 设置随机种子
    set_seed(42)
    
    # 定义图像变换 (由于图像已预处理为灰度并调整大小，这里只需要ToTensor)
    transform = transforms.Compose([
        transforms.ToTensor(), # 将 PIL 图像或 numpy.ndarray (H x W x C) 转换为 (C x H x W) 张量，并将像素值从 [0, 255] 缩放到 [0.0, 1.0]
    ])
    
    train_dataset = MPIIGazeSingleEyeDataset(
        root_dir=str(PROCESSED_DATASET_ROOT), # 使用预处理数据路径
        transform=transform,
        test_split=config.TEST_SPLIT_RATIO, # 使用config中的配置
        is_test=False
    )
    
    test_dataset = MPIIGazeSingleEyeDataset(
        root_dir=str(PROCESSED_DATASET_ROOT), # 使用预处理数据路径
        transform=transform,
        test_split=config.TEST_SPLIT_RATIO, # 使用config中的配置
        is_test=True
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=config.DATALOADER_NUM_WORKERS, # 使用config中的配置
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=config.DATALOADER_NUM_WORKERS, # 使用config中的配置
        pin_memory=True
    )
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 创建模型
    # EYE_IMAGE_SIZE 仍然从 config 中获取，用于模型定义
    model = SingleEyeGazeCNN(input_size=config.EYE_IMAGE_SIZE).to(DEVICE) 
    
    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # 混合精度训练
    scaler = GradScaler(enabled=(DEVICE == 'cuda'))
    
    # 创建结果保存目录 - 从config中获取
    # results_dir = BASE_DIR / "results" / "single_eye" # 旧的定义
    results_dir = config.SINGLE_EYE_RESULTS_DIR # 使用config中的路径
    # os.makedirs(results_dir, exist_ok=True) # config.py中已确保目录存在
    predictions_save_dir = results_dir / "predictions"
    models_save_dir = results_dir / "models"  # 新增：每轮模型保存目录
    os.makedirs(predictions_save_dir, exist_ok=True) # 创建预测图像的子目录
    os.makedirs(models_save_dir, exist_ok=True) # 创建模型保存子目录
    
    # 记录训练和测试指标
    train_losses = []
    test_losses = []
    test_euclidean_distances = []
    test_angular_errors = []
    
    # 指标文件路径
    metrics_file = results_dir / 'training_metrics.json'
    
    # 检查是否存在之前的训练结果，如果存在则加载
    start_epoch = 0
    best_test_loss = float('inf')
    
    if os.path.exists(metrics_file):
        print(f"找到之前的训练指标文件: {metrics_file}")
        with open(metrics_file, 'r') as f:
            metrics_data = json.load(f)
            train_losses = metrics_data['train_losses']
            test_losses = metrics_data['test_losses']
            test_euclidean_distances = metrics_data['test_euclidean_distances']
            test_angular_errors = metrics_data['test_angular_errors']
            
            if len(test_losses) > 0:
                best_test_loss = min(test_losses)
                start_epoch = len(train_losses)
                print(f"将从第 {start_epoch+1} 轮继续训练")
                
                # 加载最后一轮的模型
                last_model_path = models_save_dir / f'model_epoch_{start_epoch}.pth'
                if os.path.exists(last_model_path):
                    print(f"加载上一轮模型: {last_model_path}")
                    model.load_state_dict(torch.load(last_model_path))
                else:
                    print(f"未找到上一轮模型，将从头开始训练")
                    start_epoch = 0
    
    # 训练循环
    for epoch in range(start_epoch, NUM_EPOCHS):
        # 训练阶段
        model.train()
        running_loss = 0.0
        epoch_start_time = time.time()  # 记录每轮开始时间
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for images, labels in progress_bar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            with autocast(device_type=DEVICE, enabled=(DEVICE == 'cuda')):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item() * images.size(0)
            progress_bar.set_postfix({"loss": loss.item()})
        
        avg_train_loss = running_loss / len(train_dataset)
        train_losses.append(avg_train_loss)
        
        # 测试阶段
        test_loss, test_euclidean, test_angular, test_preds, test_targets = evaluate(
            model, test_loader, criterion
        )
        
        test_losses.append(test_loss)
        test_euclidean_distances.append(test_euclidean)
        test_angular_errors.append(test_angular)
        
        # 更新学习率
        scheduler.step(test_loss)
        
        # 可视化预测结果 - 确保每轮都保存
        visualize_predictions(
            test_preds, test_targets, epoch + 1, 
            save_dir=predictions_save_dir
        )
        
        # 保存当前轮次的模型
        current_model_path = models_save_dir / f'model_epoch_{epoch+1}.pth'
        torch.save(model.state_dict(), current_model_path)
        print(f"当前轮次模型已保存到 {current_model_path}")
        
        # 保存最佳模型
        if epoch == 0 or test_loss < min(test_losses[:-1]):
            # 使用 config.py 中定义的路径来保存模型
            torch.save(model.state_dict(), config.get_model_save_path('single_eye_cnn'))
            print(f"最佳模型已保存到 {config.get_model_save_path('single_eye_cnn')}")
        
        # 保存训练指标到JSON文件
        metrics_data = {
            'train_losses': train_losses,
            'test_losses': test_losses,
            'test_euclidean_distances': test_euclidean_distances,
            'test_angular_errors': test_angular_errors,
            'best_epoch': train_losses.index(min(train_losses)) + 1,
            'best_test_loss': best_test_loss
        }
        
        with open(metrics_file, 'w') as f:
            json.dump(metrics_data, f, indent=4)
        
        # 计算并打印每轮耗时
        epoch_time = time.time() - epoch_start_time
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - "
              f"Time: {epoch_time:.2f}s - "
              f"Train Loss: {avg_train_loss:.6f} - "
              f"Test Loss: {test_loss:.6f} - "
              f"Euclidean Dist: {test_euclidean:.4f} - "
              f"Angular Error: {test_angular:.2f}°")
        
        # 清理GPU内存
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    
        # 绘制训练曲线
        plt.figure(figsize=(18, 5)) # 调整宽度以容纳更多信息
        
        plt.subplot(1, 3, 1)
        plt.plot(train_losses, label='Train Loss')
        plt.plot(test_losses, label='Test Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.title('Training and Test Loss (SingleEyeCNN)')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 3, 2)
        plt.plot(test_euclidean_distances, label='Euclidean Distance')
        plt.xlabel('Epoch')
        plt.ylabel('Euclidean Distance')
        plt.title('Test Euclidean Distance (SingleEyeCNN)')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 3, 3)
        plt.plot(test_angular_errors, label='Angular Error')
        plt.xlabel('Epoch')
        plt.ylabel('Angular Error (degrees)')
        plt.title('Test Angular Error (SingleEyeCNN)')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        curves_path = results_dir / 'training_curves_single_eye.png'
        plt.savefig(curves_path)
        plt.close()
        print(f"\n训练曲线图已保存到 {curves_path}")
        
        # 最终性能报告
        if test_losses:
            print(f"\n训练完成！")
            print(f"  最终测试损失: {test_losses[-1]:.6f}")
            print(f"  最终欧几里得距离: {test_euclidean_distances[-1]:.4f}")
            print(f"  最终角度误差: {test_angular_errors[-1]:.2f}°")
            print(f"  最佳测试损失: {min(test_losses):.6f}")
        else:
            print("\n训练未产生任何测试结果。")

if __name__ == "__main__":
    train()