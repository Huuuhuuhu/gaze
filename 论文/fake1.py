import matplotlib.pyplot as plt
import numpy as np
import os

# 设置中文字体，确保图表中的中文能够正确显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

# 创建保存图片的目录
output_dir = "./" # 按照您当前文件中的设置
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def plot_ablation_study():
    """
    生成消融实验结果图。
    """
    labels = ['MobileViT (完整模型)', 'MobileViT (无自注意力)', 'MobileViT (无多尺度融合)']
    # 基于 MobileViT 约10°的误差，移除模块后误差应上升
    angular_errors = [10.2, 12.5, 11.8]  # 示例数据，符合预期

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    rects = ax.bar(x, angular_errors, width, label='平均角误差 (°)')

    ax.set_ylabel('平均角误差 (°)')
    ax.set_title('消融实验结果分析 (基于MobileViT)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    ax.bar_label(rects, padding=3)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_study.png"))
    plt.close(fig)
    print(f"消融实验图已保存至 {os.path.join(output_dir, 'ablation_study.png')}")

def plot_calibration_effect():
    """
    生成校准效果分析图。
    9点校准作为基线，其误差为10.2°。
    """
    # 调整标签和数据，以9点校准为基线 (10.2°)
    labels = ['无校准', '5点校准', '9点校准 (基线)', '16点校准']
    # 9点校准误差设为10.2°
    # 无校准误差应高于9点校准 (例如13.5°)
    # 5点校准误差介于无校准和9点校准之间 (例如11.8°)
    # 16点校准误差应优于9点校准 (例如10.1°)
    angular_errors = [13.5, 11.8, 10.2, 10.1]  # 更新后的示例数据

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    # 突出显示9点校准的基线
    colors = ['lightcoral', 'lightskyblue', 'cornflowerblue', 'lightgreen']
    rects = ax.bar(x, angular_errors, width, label='平均角误差 (°)', color=colors)

    ax.set_ylabel('平均角误差 (°)')
    ax.set_title('不同点数校准对平均角误差的影响 (MobileViT)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    ax.bar_label(rects, padding=3)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "calibration_effect.png"))
    plt.close(fig)
    print(f"校准效果图已保存至 {os.path.join(output_dir, 'calibration_effect.png')}")

def plot_robustness_analysis():
    """
    生成鲁棒性分析图。
    包含光照、头部姿态和佩戴眼镜三种情况。
    基于9点校准后的10.2°作为基准。
    """
    # 1. 光照条件
    light_labels = ['正常光照', '低光照', '强光照']
    # 基于9点校准后的10.2°作为基准进行波动
    base_error_robustness = 10.2 # 与9点校准基线一致
    light_errors = [base_error_robustness, base_error_robustness + 1.5, base_error_robustness + 1.0] # e.g., 10.2, 11.7, 11.2

    # 2. 头部姿态
    pose_labels = ['正向视角', '轻微左右偏转', '轻微上下偏转']
    pose_errors = [base_error_robustness, base_error_robustness + 1.8, base_error_robustness + 1.6] # e.g., 10.2, 12.0, 11.8

    # 3. 佩戴眼镜
    glasses_labels = ['未佩戴眼镜', '佩戴眼镜']
    glasses_errors = [base_error_robustness, base_error_robustness + 2.5] # e.g., 10.2, 12.7

    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('模型鲁棒性分析 (MobileViT, 基于9点校准)', fontsize=16)

    # 光照条件子图
    rects1 = axs[0].bar(light_labels, light_errors, color=['cornflowerblue', 'lightsteelblue', 'lavender'])
    axs[0].set_title('不同光照条件')
    axs[0].set_ylabel('平均角误差 (°)')
    axs[0].bar_label(rects1, padding=3)
    axs[0].set_ylim(0, max(light_errors + pose_errors + glasses_errors) * 1.2) # 统一Y轴上限


    # 头部姿态子图
    rects2 = axs[1].bar(pose_labels, pose_errors, color=['mediumseagreen', 'palegreen', 'lightgreen'])
    axs[1].set_title('不同头部姿态')
    axs[1].bar_label(rects2, padding=3)
    axs[1].set_ylim(0, max(light_errors + pose_errors + glasses_errors) * 1.2) # 统一Y轴上限

    # 佩戴眼镜子图
    rects3 = axs[2].bar(glasses_labels, glasses_errors, color=['salmon', 'lightcoral'])
    axs[2].set_title('佩戴眼镜情况')
    axs[2].bar_label(rects3, padding=3)
    axs[2].set_ylim(0, max(light_errors + pose_errors + glasses_errors) * 1.2) # 统一Y轴上限

    fig.tight_layout(rect=[0, 0, 1, 0.96]) # 调整布局以适应总标题
    plt.savefig(os.path.join(output_dir, "robustness_analysis.png"))
    plt.close(fig)
    print(f"鲁棒性分析图已保存至 {os.path.join(output_dir, 'robustness_analysis.png')}")

if __name__ == '__main__':
    plot_ablation_study()
    plot_calibration_effect()
    plot_robustness_analysis()
    print(f"所有图片已生成完毕，保存在 '{output_dir}' 目录下。")