# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from typing import List

class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, d: int, p_drop: float):
        super().__init__()
        pad = (k-1)//2 * d
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=d)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=d)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(p_drop)
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act2 = nn.ReLU(inplace=True)
    def forward(self, x):
        y = self.conv1(x); y = self.bn1(y); y = self.act1(y)
        y = self.conv2(y); y = self.bn2(y); y = self.dropout(y)
        x = self.down(x)
        return self.act2(x + y)

class TCNForces(nn.Module):
    def __init__(self, in_channels: int, tcn_channels: List[int], kernel_size: int, dropout: float, num_classes: int, multi_task: bool):
        super().__init__()
        chs = [in_channels] + tcn_channels
        blocks = []
        for i in range(len(tcn_channels)):
            blocks.append(TemporalBlock(chs[i], chs[i+1], kernel_size, d=2**i, p_drop=dropout))
        self.tcn = nn.Sequential(*blocks)
        feat_dim = tcn_channels[-1]
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.multi_task = multi_task
        if multi_task:
            self.head = nn.Linear(feat_dim, num_classes)  # 7个独立二分类logits
        else:
            self.head = nn.Linear(feat_dim, num_classes)
    def forward(self, x):
        # x: (B,C,T)
        h = self.tcn(x)
        h = self.pool(h).squeeze(-1)
        logits = self.head(h)
        return logits


class MultiBranchTCNForces(nn.Module):
    """Four physical-channel TCN branches followed by feature fusion.

    ``rich16`` is ordered by feature family (raw train-z, raw window-z,
    signed-difference train-z, signed-difference window-z), with L-pressure,
    L-shear, R-pressure and R-shear inside each family. Each branch therefore
    receives the four complementary representations of one physical channel.
    """
    def __init__(self, branch_channels: List[int], kernel_size: int, dropout: float, num_classes: int, pooling: str = "mean"):
        super().__init__()
        self.channel_indices = (
            (0, 4, 8, 12),
            (1, 5, 9, 13),
            (2, 6, 10, 14),
            (3, 7, 11, 15),
        )
        branches = []
        for _ in self.channel_indices:
            chs = [4] + branch_channels
            blocks = [
                TemporalBlock(chs[i], chs[i + 1], kernel_size, d=2 ** i, p_drop=dropout)
                for i in range(len(branch_channels))
            ]
            branches.append(nn.Sequential(*blocks))
        self.branches = nn.ModuleList(branches)
        if pooling not in {"mean", "meanmax"}:
            raise ValueError(f"Unsupported pooling: {pooling}")
        self.pooling = pooling
        pooled_multiplier = 2 if pooling == "meanmax" else 1
        fused_dim = 4 * branch_channels[-1] * pooled_multiplier
        hidden = max(32, branch_channels[-1] * 2)
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        if x.shape[1] != 16:
            raise ValueError(f"MultiBranchTCNForces expects rich16 input, got {x.shape[1]} channels")
        pooled = []
        for indices, branch in zip(self.channel_indices, self.branches):
            h = branch(x[:, indices, :])
            mean = h.mean(dim=-1)
            pooled.append(torch.cat([mean, h.amax(dim=-1)], dim=1) if self.pooling == "meanmax" else mean)
        return self.fusion(torch.cat(pooled, dim=1))
