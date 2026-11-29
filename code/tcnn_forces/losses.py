# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from typing import Dict

class MultiTaskLossStable(nn.Module):
    """对每个任务使用BCEWithLogits，并采用不确定性加权，总损失稳定。"""
    def __init__(self, num_tasks: int, label_smoothing: float = 0.0):
        super().__init__()
        self.num_tasks = num_tasks
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.smooth = label_smoothing
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        # logits/targets: (B, num_tasks)
        if self.smooth > 0:
            targets = targets * (1 - self.smooth) + 0.5 * self.smooth
        per_task = self.bce(logits, targets).mean(dim=0)  # (num_tasks,)
        # 防止log_var过大/过小，并与logits同设备
        log_vars = torch.clamp(self.log_vars.to(per_task.device), -5.0, 5.0)
        weights = torch.exp(-log_vars)
        total = (weights * per_task + log_vars).sum()
        return {"total": total, "per_task": per_task.detach(), "weights": weights.detach()}

class SingleTaskLoss(nn.Module):
    def __init__(self, label_smoothing: float = 0.0, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        loss = self.ce(logits, targets)
        return {"total": loss}
