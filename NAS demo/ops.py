# NNI搜索依赖的算子库
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ==========================================
# 辅助函数：安全动态生成 GroupNorm
# ==========================================
def get_safe_groupnorm(channels, target_groups=8):
    """
    动态计算安全的 num_groups。
    确保 channels 能被 num_groups 整除，避免 GroupNorm 报错。
    """
    num_groups = math.gcd(channels, target_groups)
    return nn.GroupNorm(num_groups=num_groups, num_channels=channels)

# ==========================================
#  ConvBlock
# ==========================================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel_type, stride):
        super().__init__()
        self.k_str = str(kernel_type) 
        
        # 1. 深度可分离高通滤波 (hp_dw_): 剥离背景，保留高频残差
        if self.k_str.startswith('hp_dw_'):
            ks = int(self.k_str.split('_')[2])
            padding = ks // 2
            self.base_conv = nn.Conv2d(in_c, in_c, ks, stride=stride, padding=padding, groups=in_c, bias=False)
            self.point_conv = nn.Conv2d(in_c, out_c, 1, bias=False)
            self.local_avg = nn.AvgPool2d(ks, stride=1, padding=padding)
            self.norm = get_safe_groupnorm(out_c, target_groups=8)
            self.relu = nn.ReLU(inplace=True)
            
        # 2. 非对称卷积 (Asym): 捕捉横竖交错的正交网格
        elif self.k_str.startswith('asym_'):
            ks = int(self.k_str.split('_')[1])
            padding = ks // 2
            self.conv = nn.Sequential(
                nn.Conv2d(in_c, out_c, (ks, 1), stride=(stride, 1), padding=(padding, 0), bias=False),
                nn.Conv2d(out_c, out_c, (1, ks), stride=(1, stride), padding=(0, padding), bias=False),
                get_safe_groupnorm(out_c, target_groups=8),
                nn.ReLU(inplace=True)
            )
            
        # 3. 深度可分离卷积 (DW): 强制特征解耦，保留碎片化纹理
        elif self.k_str.startswith('dw_'):
            ks = int(self.k_str.split('_')[1])
            padding = ks // 2
            self.conv = nn.Sequential(
                nn.Conv2d(in_c, in_c, ks, stride=stride, padding=padding, groups=in_c, bias=False),
                nn.Conv2d(in_c, out_c, 1, bias=False),
                get_safe_groupnorm(out_c, target_groups=8),
                nn.ReLU(inplace=True)
            )
            
        # 4. 空洞卷积 (Dilated): 捕获离散结构的跨度
        elif self.k_str.startswith('dil_'):
            ks = int(self.k_str.split('_')[1])
            dilation = 2 # 固定空洞率为2
            padding = (dilation * (ks - 1)) // 2
            self.conv = nn.Sequential(
                nn.Conv2d(in_c, out_c, ks, stride=stride, padding=padding, dilation=dilation, bias=False),
                get_safe_groupnorm(out_c, target_groups=8),
                nn.ReLU(inplace=True)
            )
            
        # 5. 水平矩形卷积 (Rect_H): 流线型狭长跨度捕捉
        elif self.k_str.startswith('rect_h_'):
            parts = self.k_str.split('_')[2].split('x')
            h_k, w_k = int(parts[0]), int(parts[1])
            pad_h, pad_w = h_k // 2, w_k // 2
            self.conv = nn.Sequential(
                nn.Conv2d(in_c, out_c, (h_k, w_k), stride=stride, padding=(pad_h, pad_w), bias=False),
                get_safe_groupnorm(out_c, target_groups=8),
                nn.ReLU(inplace=True)
            )
            
        # 6. 经典标准卷积 (如 "3", "5", "7"): 平滑低频曲率
        else:
            ks = int(self.k_str) # 【核心修复点】：强制把 "5" 转化为整数 5
            padding = ks // 2
            self.conv = nn.Sequential(
                nn.Conv2d(in_c, out_c, ks, stride=stride, padding=padding, bias=False),
                get_safe_groupnorm(out_c, target_groups=8),
                nn.ReLU(inplace=True)
            )
            
    def forward(self, x):
        # 高通滤波因为涉及残差相减，需要特殊的 forward 流水线
        if self.k_str.startswith('hp_dw_'):
            raw_feat = self.base_conv(x)
            high_pass_feat = raw_feat - self.local_avg(raw_feat)
            return self.relu(self.norm(self.point_conv(high_pass_feat)))
        # 其他所有算子直接过 Sequential 即可
        else:
            return self.conv(x)

# ==========================================
# PoolBlock
# ==========================================
class PoolBlock(nn.Module):
    def __init__(self, pool_type):
        super().__init__()
        
        if pool_type == 'max':
            self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        elif pool_type == 'avg':
            self.pool = nn.AvgPool2d(3, stride=2, padding=1)
            
        elif pool_type == 'max_s1':
            self.pool = nn.MaxPool2d(3, stride=1, padding=1)
        elif pool_type == 'avg_s1':
            self.pool = nn.AvgPool2d(3, stride=1, padding=1)
            
        else:
            self.pool = nn.Identity()
            
    def forward(self, x):
        return self.pool(x)
# ==========================================
# SkipMatcher
# ==========================================
class SkipMatcher(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        # 1x1 卷积对齐通道数
        self.proj = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, bias=False),
            
            get_safe_groupnorm(out_c, target_groups=8) 
        )
        
    def forward(self, x, target_size):
        
        x_matched = F.interpolate(x, size=target_size, mode='nearest')
        return self.proj(x_matched)