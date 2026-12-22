import torch
import torch.nn as nn
from ops import ConvBlock, PoolBlock, SkipMatcher

class MacroBiasNet(nn.Module):
    def __init__(self, genome, num_classes=6):
        super().__init__()
        self.genome = genome
        # 从基因中读取特征读取层（截断层），默认为 4
        self.readout_stage = genome.get("readout_stage", 4)
        
        # 宏观通道设计
        self.C = [3, 32, 64, 128, 256, 256]
        
        # Stage 1
        self.s1_conv = ConvBlock(self.C[0], self.C[1], genome["stage1_ks"], genome["stage1_stride"])
        self.s1_pool = PoolBlock(genome["stage1_pool"])
        
        # Stage 2
        self.s2_conv = ConvBlock(self.C[1], self.C[2], genome["stage2_ks"], genome["stage2_stride"])
        self.s2_pool = PoolBlock(genome["stage2_pool"])
        self.s2_skip = self._build_skip(genome.get("stage2_skip", "none"), target_ch=self.C[2])
        
        # Stage 3
        self.s3_conv = ConvBlock(self.C[2], self.C[3], genome["stage3_ks"], genome["stage3_stride"])
        self.s3_pool = PoolBlock(genome["stage3_pool"])
        self.s3_skip = self._build_skip(genome.get("stage3_skip", "none"), target_ch=self.C[3])

        # Stage 4
        self.s4_conv = ConvBlock(self.C[3], self.C[4], genome["stage4_ks"], genome["stage4_stride"])
        self.s4_pool = PoolBlock(genome["stage4_pool"])
        self.s4_skip = self._build_skip(genome.get("stage4_skip", "none"), target_ch=self.C[4])

        # Stage 5 
        self.s5_conv = ConvBlock(self.C[4], self.C[5], genome.get("stage5_ks", "3"), genome.get("stage5_stride", 1))
        self.s5_pool = PoolBlock(genome.get("stage5_pool", "none"))
        self.s5_skip = self._build_skip(genome.get("stage5_skip", "none"), target_ch=self.C[5])

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.classifier = nn.Linear(self.C[5], num_classes) 

    def _build_skip(self, skip_type, target_ch):
        if skip_type == "none" or skip_type is None: return None
        if skip_type == "from_raw": return SkipMatcher(self.C[0], target_ch)
        if skip_type == "from_stage1": return SkipMatcher(self.C[1], target_ch)
        if skip_type == "from_stage2": return SkipMatcher(self.C[2], target_ch)
        if skip_type == "from_stage3": return SkipMatcher(self.C[3], target_ch)
        if skip_type == "from_stage4": return SkipMatcher(self.C[4], target_ch) 
        return None

    def forward(self, x, return_features=False):
        
        feats = {"from_raw": x}
        
        # Stage 1
        out1 = self.s1_pool(self.s1_conv(x))
        feats["from_stage1"] = out1
        
        # Stage 2
        out2 = self.s2_pool(self.s2_conv(out1))
        if self.s2_skip:
            source_feat = feats[self.genome["stage2_skip"]]
            target_size = out2.shape[2:] 
            out2 = out2 + self.s2_skip(source_feat, target_size)
        feats["from_stage2"] = out2
            
        # Stage 3
        out3 = self.s3_pool(self.s3_conv(out2))
        if self.s3_skip:
            source_feat = feats[self.genome["stage3_skip"]]
            target_size = out3.shape[2:]  
            out3 = out3 + self.s3_skip(source_feat, target_size)
        feats["from_stage3"] = out3
            
        if self.readout_stage == 3 and return_features:
            return out3, None  # 返回 4D 张量，忽略分类器输出
            
        # Stage 4
        out4 = self.s4_pool(self.s4_conv(out3))
        if self.s4_skip:
            source_feat = feats[self.genome["stage4_skip"]]
            target_size = out4.shape[2:] 
            out4 = out4 + self.s4_skip(source_feat, target_size)
        
        feats["from_stage4"] = out4 
        
        if self.readout_stage == 4 and return_features:
            return out4, None
            
        # Stage 5 
        out5 = self.s5_pool(self.s5_conv(out4))
        if self.s5_skip:
            source_feat = feats.get(self.genome.get("stage5_skip", "none"))
            if source_feat is not None:
                target_size = out5.shape[2:]  
                out5 = out5 + self.s5_skip(source_feat, target_size)
        feats["from_stage5"] = out5
        
        if self.readout_stage == 5 and return_features:
            return out5, None
            
        features = self.global_pool(out5).flatten(1) 
        logits = self.classifier(features)
        
        if return_features:
            return features, logits
        return logits