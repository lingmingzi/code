#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
新版模型辅助模块 - Position Encoder
将 125 维原始位置特征压缩到 32 维
"""

import torch
import torch.nn as nn
from typing import List


class PositionEncoder(nn.Module):
    """位置编码器: 125 维 → 64 维 → 32 维"""

    def __init__(self, input_dim: int = 125, hidden: int = 64, output_dim: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 125) → (B, 32)"""
        return self.mlp(x)


class UnitEncoder(nn.Module):
    """单位通用编码器: 36 维 → 32 维 → 16 维"""

    def __init__(self, input_dim: int = 36, hidden: int = 32, output_dim: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 36) → (B, 16)"""
        return self.mlp(x)


def make_fc_layer(in_features: int, out_features: int, use_bias: bool = True):
    """创建标准全连接层 (正交初始化)"""
    fc = nn.Linear(in_features, out_features, bias=use_bias)
    nn.init.orthogonal_(fc.weight)
    if use_bias:
        nn.init.zeros_(fc.bias)
    return fc


class MLP(nn.Module):
    """通用 MLP 模块"""

    def __init__(
        self,
        fc_feat_dim_list: List[int],
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
    ):
        super().__init__()
        self.fc_layers = nn.Sequential()
        for i in range(len(fc_feat_dim_list) - 1):
            fc_layer = make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1])
            self.fc_layers.add_module(f"{name}_fc{i + 1}", fc_layer)
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module(
                    f"{name}_non_linear{i + 1}", non_linearity()
                )

    def forward(self, data):
        return self.fc_layers(data)
