import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


# ==========================================
# 1. 数据预处理工具函数 (差分图与位移场)
# ==========================================
def compute_diff_map(I_t, I_ref):
    """
    计算差分图并归一化到 [-1, 1] 区间
    I_t, I_ref shape: (B, 3, H, W)
    """
    I_diff = I_t - I_ref
    # 简单的 Min-Max 归一化映射到 [-1, 1]
    # 实际工程中可能需要基于暗通道和亮通道做更精细的截断或非线性映射
    I_diff_min = I_diff.amin(dim=(1, 2, 3), keepdim=True)
    I_diff_max = I_diff.amax(dim=(1, 2, 3), keepdim=True)
    I_diff_norm = 2.0 * (I_diff - I_diff_min) / (I_diff_max - I_diff_min + 1e-6) - 1.0
    return I_diff_norm


def mock_interpolate_flow_fields(markers_u, markers_v, H, W):
    """
    模拟将离散的标记点位移矢量插值为连续的 U 场和 V 场
    实际工程中通常使用 scipy.interpolate.griddata 或 OpenCV 的插值算法
    返回 shape: (B, 2, H, W) 的位移场图
    """
    B = markers_u.shape[0]
    # 这里用全零张量模拟插值后的 U, V 场 (为了演示网络输入)
    flow_field = torch.zeros(B, 2, H, W).to(markers_u.device)
    return flow_field


# ==========================================
# 2. 局部感知：基于 MLP 的梯度估计 (映射至 gx, gy)
# 对应文中提到的 3 层 MLP：输入 (R, G, B, x, y)，输出 (gx, gy)
# ==========================================
class GradientMLP(nn.Module):
    def __init__(self):
        super(GradientMLP, self).__init__()
        # 5维输入 -> 64隐藏层 -> 128隐藏层 -> 2维输出
        self.net = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2)
        )

    def forward(self, pixel_features):
        """
        pixel_features shape: (B, N, 5) 其中 N 是采样的像素点数量
        返回: (B, N, 2) 对应 (gx, gy)
        """
        return self.net(pixel_features)


# ==========================================
# 3. 全局融合：轻量级 CNN 架构 (适应 6 通道输入)
# 通道 1-3: Diff Map, 通道 4: Depth Map, 通道 5-6: U, V 位移场
# ==========================================
class MultiChannelTactileCNN(nn.Module):
    def __init__(self, in_channels=6, num_classes=6):  # 假设 num_classes=6 是预测 6D 力矩
        super(MultiChannelTactileCNN, self).__init__()

        # 选用轻量级的 ResNet18 作为 Backbone
        resnet = models.resnet18(pretrained=False)  # 输入通道变了，无法直接使用原始预训练权重

        # 核心修改：将输入层 (conv1) 修改为接受 in_channels (6) 个通道
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # 保留 ResNet18 的后续层
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool

        # 修改全连接层用于特定任务（例如 6D 力/力矩回归或分类）
        self.fc = nn.Linear(resnet.fc.in_features, num_classes)

    def forward(self, stacked_features):
        """
        stacked_features shape: (B, 6, H, W)
        """
        x = self.conv1(stacked_features)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        output = self.fc(x)
        return output