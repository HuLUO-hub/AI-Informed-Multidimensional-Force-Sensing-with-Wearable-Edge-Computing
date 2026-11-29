# -*- coding: utf-8 -*-
from typing import Dict, List
import numpy as np
import itertools
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float | np.ndarray]:
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm}


def save_confusion_matrix_svg(cm: np.ndarray, class_names: List[str], path: str):
    """保存精美的混淆矩阵为SVG格式"""
    # 计算百分比矩阵
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    
    # 使用更精美的配色方案
    cmap = plt.cm.Blues
    
    # 创建热力图
    im = ax.imshow(cm_percent, interpolation='nearest', cmap=cmap)
    
    # 添加颜色条
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Percentage (%)', rotation=270, labelpad=20, fontsize=12)
    
    # 设置标题和标签
    ax.set_title('Confusion Matrix\n(Percentage of True Labels)', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=14, fontweight='bold')
    
    # 设置刻度
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    
    # 添加文本注释（显示数量和百分比）
    thresh = cm_percent.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_percent[i, j] > thresh else "black"
            ax.text(j, i, f'{cm[i, j]}\n({cm_percent[i, j]:.1f}%)',
                    ha='center', va='center',
                    color=color, fontsize=10, fontweight='bold')
    
    # 添加网格线
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # 调整布局
    fig.tight_layout()
    
    # 保存为SVG
    fig.savefig(path, format='svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)

# --- New: per-class metrics & plotting utilities ---

def compute_per_class_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, np.ndarray]:
    """Return per-class precision/recall/f1 and support arrays (shape: [num_classes])."""
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    return {"precision": prec, "recall": rec, "f1": f1, "support": support}


def save_training_curves_svg(history: Dict[str, List[float]], path: str):
    """Save training curves including train_loss, val_f1 and val_acc to an SVG file."""
    epochs = list(range(1, len(history.get('train_loss', [])) + 1))
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    if 'train_loss' in history:
        ax.plot(epochs, history['train_loss'], label='Train Loss', marker='o')
    if 'val_f1' in history:
        ax.plot(epochs, history['val_f1'], label='Val F1', marker='s')
    if 'val_acc' in history:
        ax.plot(epochs, history['val_acc'], label='Val Acc', marker='^')
    ax.set_xlabel('Epoch')
    ax.set_title('Training Curves')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, format='svg')
    plt.close(fig)


essential_colors = ['#4C72B0', '#55A868', '#C44E52']

def save_per_class_bars_svg(metrics: Dict[str, np.ndarray], class_names: List[str], path: str):
    """Plot per-class precision/recall/F1 as grouped bars and save to SVG."""
    prec = metrics['precision']
    rec = metrics['recall']
    f1 = metrics['f1']
    n = len(class_names)
    x = np.arange(n)
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(8, n*0.8), 5), dpi=120)
    ax.bar(x - width, prec, width, label='Precision', color=essential_colors[0])
    ax.bar(x, rec, width, label='Recall', color=essential_colors[1])
    ax.bar(x + width, f1, width, label='F1', color=essential_colors[2])
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Per-class Metrics')
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, format='svg')
    plt.close(fig)