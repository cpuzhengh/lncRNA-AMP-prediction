#!/usr/bin/env python3
"""
Transformer 最终训练脚本 - 使用网格搜索最优参数，生成 Nature 风格 Loss 曲线
不依赖超参数搜索，直接训练并画图
用法:
    python transformer_final_loss.py                      # 从头训练
    python transformer_final_loss.py --resume             # 断点续训
    python transformer_final_loss.py --final_epochs 200   # 指定轮数
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import math
import os
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
import json
import argparse
import random
import matplotlib.pyplot as plt
# ★ PDF/PS 导出设置：文字保持文本对象（不转曲），TrueType 嵌入，Illustrator 可编辑
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'  # SVG 文字保持文本对象，AI 可编辑
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, matthews_corrcoef

# ========== 设备配置 ==========
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ========== 设置随机种子（确保可复现）==========
def set_seed(seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ========== BLOSUM62 矩阵 ==========
BLOSUM62 = {
    'A': [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    'R': [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    'N': [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    'D': [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    'C': [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    'Q': [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    'E': [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    'G': [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    'H': [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    'I': [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    'L': [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    'K': [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    'M': [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    'F': [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    'P': [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    'S': [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    'T': [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    'W': [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    'Y': [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    'V': [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
    'X': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWYX'
aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
vocab_size = len(AMINO_ACIDS)

# ========== 加载 AAIndex 特征 ==========
def load_aa_index_features(file_path=(MODEL_DIR / 'features/aaindex6.xlsx')):
    aa_index_df = pd.read_excel(file_path)
    feature_dict = {}

    if 'Name' not in aa_index_df.columns:
        raise ValueError("AAIndex文件必须包含'Name'列")

    for _, row in aa_index_df.iterrows():
        aa = row['Name']
        features = [val for col, val in row.items() if col != 'Name' and isinstance(val, (int, float))]
        feature_dict[aa] = features

    all_features = np.array(list(feature_dict.values()))
    mean_features = np.mean(all_features, axis=0).tolist()
    feature_dict['X'] = mean_features

    print(f"Loaded AAIndex features for {len(feature_dict)} amino acids")
    print(f"Feature dimension: {len(mean_features)}")

    return feature_dict, len(mean_features)

# ========== 数据集类 ==========
class HybridFeatureDataset(torch.utils.data.Dataset):
    def __init__(self, file_path, aa_index_features, blosum_dim, aa_index_dim):
        self.sequences = []
        self.labels = []
        self.aa_index_features = aa_index_features
        self.blosum_dim = blosum_dim
        self.aa_index_dim = aa_index_dim

        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                seq, label = parts[0], int(parts[1])
                self.sequences.append(seq)
                self.labels.append(label)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        indices = []
        blosum_matrix = np.zeros((50, self.blosum_dim))
        aaindex_matrix = np.zeros((50, self.aa_index_dim))

        for i, aa in enumerate(seq[:50]):
            idx_val = aa_to_idx.get(aa, aa_to_idx['X'])
            indices.append(idx_val)
            blosum_matrix[i] = BLOSUM62.get(aa, BLOSUM62['X'])
            aaindex_matrix[i] = self.aa_index_features.get(aa, self.aa_index_features['X'])

        if len(seq) < 50:
            for i in range(len(seq), 50):
                indices.append(aa_to_idx['X'])
                blosum_matrix[i] = BLOSUM62['X']
                aaindex_matrix[i] = self.aa_index_features['X']
        else:
            indices = indices[:50]

        return {
            'indices': torch.tensor(indices, dtype=torch.long),
            'blosum': torch.tensor(blosum_matrix, dtype=torch.float32),
            'aaindex': torch.tensor(aaindex_matrix, dtype=torch.float32),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ========== 位置编码 ==========
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=50):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

# ========== 注意力池化 ==========
class AttentionPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        weights = torch.softmax(self.attention(x), dim=1)
        return torch.sum(weights * x, dim=1)

# ========== Transformer 模型 ==========
class HybridTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, blosum_dim, aa_index_dim,
                 num_heads, ff_dim, num_layers, dropout):
        super(HybridTransformer, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim

        # 维度兼容性硬检查（不满足直接报错，杜绝静默改维度）
        assert total_feature_dim % num_heads == 0, (
            f"d_model ({total_feature_dim}) must be divisible by num_heads ({num_heads})"
        )

        self.feature_fusion = nn.Sequential(
            nn.Linear(total_feature_dim, total_feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.pos_encoder = PositionalEncoding(total_feature_dim, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=total_feature_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.pool = AttentionPooling(total_feature_dim)

        self.classifier = nn.Sequential(
            nn.Linear(total_feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

    def forward(self, inputs):
        indices = inputs['indices']
        blosum = inputs['blosum']
        aaindex = inputs['aaindex']

        embed_out = self.embedding(indices)
        combined = torch.cat([embed_out, blosum, aaindex], dim=2)

        fused = self.feature_fusion(combined)
        fused = self.pos_encoder(fused)
        transformer_out = self.transformer(fused)
        pooled = self.pool(transformer_out)
        return self.classifier(pooled)

# ========== 训练函数（记录每步 loss）==========
def train_epoch(model, dataloader, criterion, optimizer, device, global_step=0, step_losses=None):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for batch in dataloader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != 'label'}
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # ★ 记录每步 loss
        if step_losses is not None:
            step_losses.append((global_step, loss.item()))

        global_step += 1
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return total_loss / len(dataloader), correct / total, global_step, step_losses

# ========== 评估函数 ==========
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_labels, all_probs, all_preds = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != 'label'}
            labels = batch['label'].to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    metrics = {
        'loss': float(total_loss / len(dataloader)),
        'accuracy': float(accuracy_score(all_labels, all_preds)),
        'roc_auc': float(roc_auc_score(all_labels, all_probs)),
        'pr_auc': float(average_precision_score(all_labels, all_probs)),
        'f1': float(f1_score(all_labels, all_preds)),
        'mcc': float(matthews_corrcoef(all_labels, all_preds)),
    }

    return metrics, all_labels, all_probs, all_preds

# ========== ★ Nature 风格 Loss 曲线生成 ==========
def generate_nature_loss_curve(step_losses, output_dir, label=''):
    """生成 Nature 风格的 loss 曲线"""
    if len(step_losses) == 0:
        print("No step losses recorded!")
        return

    steps = np.array([s[0] for s in step_losses])
    losses = np.array([s[1] for s in step_losses])

    # 指数移动平均 (EMA) 平滑
    def ema(data, alpha=0.01):
        result = np.zeros_like(data)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
        return result

    smooth = ema(losses, alpha=0.01)

    # Nature 风格绘图
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    fig.patch.set_facecolor('white')

    # 原始 loss：浅蓝色细线，半透明
    ax.plot(steps, losses, color='#8CB4D4', linewidth=0.5, alpha=0.5, zorder=1)

    # 平滑 loss：黑色粗线
    ax.plot(steps, smooth, color='black', linewidth=1.6, zorder=3)

    # 坐标轴样式
    ax.set_xlabel('Steps', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_xlim(-max(steps)*0.02, max(steps)*1.02)

    y_min = max(0, np.min(losses) * 0.8)
    y_max = np.max(losses) * 1.1
    ax.set_ylim(y_min, y_max)

    max_step = max(steps)
    tick_positions = np.linspace(0, max_step, 6)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([f'{int(x):,}' for x in tick_positions], fontsize=9)

    for spine in ax.spines.values():
        spine.set_linewidth(1.3)
    ax.tick_params(axis='both', which='major', labelsize=9)

    if label:
        ax.text(-0.12, 1.05, label, transform=ax.transAxes, fontsize=16, fontweight='bold', va='top')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'nature_style_loss_curve.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(output_dir, 'nature_style_loss_curve.pdf'), bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(output_dir, 'nature_style_loss_curve.svg'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Nature-style loss curve saved: {output_dir}/nature_style_loss_curve.png / .pdf")

# ========== 主训练函数 ==========
def train_final_model(best_params, args):
    """使用最优参数训练最终模型，记录每步 loss"""
    set_seed(args.seed)
    print(f"\n{'='*60}")
    print("Transformer Final Training - Nature Style Loss Curve")
    print(f"{'='*60}")

    # 加载特征
    print("Loading feature data...")
    aa_index_features, aa_index_dim = load_aa_index_features(args.aa_index_path)
    blosum_dim = len(BLOSUM62['A'])
    embed_dim = best_params['embed_dim']
    total_feature_dim = embed_dim + blosum_dim + aa_index_dim
    print(f"Total feature dimension (d_model): {total_feature_dim}")
    assert total_feature_dim % best_params['num_heads'] == 0, "num_heads 必须整除总特征维度!"

    # 创建数据集
    print("Creating datasets...")
    train_dataset = HybridFeatureDataset(args.train_data, aa_index_features, blosum_dim, aa_index_dim)
    valid_dataset = HybridFeatureDataset(args.valid_data, aa_index_features, blosum_dim, aa_index_dim)
    test_dataset = HybridFeatureDataset(args.test_data, aa_index_features, blosum_dim, aa_index_dim)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=best_params['batch_size'], shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=best_params['batch_size'], shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=best_params['batch_size'], shuffle=False)

    print(f"Train samples: {len(train_dataset)}, Valid: {len(valid_dataset)}, Test: {len(test_dataset)}")
    print(f"Batch size: {best_params['batch_size']}, Steps per epoch: {len(train_loader)}")

    # 创建模型
    model = HybridTransformer(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        blosum_dim=blosum_dim,
        aa_index_dim=aa_index_dim,
        num_heads=best_params['num_heads'],
        ff_dim=best_params['ff_dim'],
        num_layers=best_params['num_layers'],
        dropout=best_params['dropout']
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=best_params['lr'], weight_decay=best_params.get('weight_decay', 1e-4))

    # 训练历史
    train_history = {'loss': [], 'acc': []}
    val_history = {'loss': [], 'acc': [], 'auc': []}
    all_step_losses = []
    global_step = 0
    best_val_auc = 0

    # 检查点路径
    checkpoint_path = os.path.join(args.output_dir, "final_checkpoint.pt")
    start_epoch = 0

    # 尝试恢复
    if os.path.exists(checkpoint_path) and args.resume:
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_auc = checkpoint['best_val_auc']
        train_history = checkpoint['train_history']
        val_history = checkpoint['val_history']
        all_step_losses = checkpoint.get('all_step_losses', [])
        global_step = checkpoint.get('global_step', 0)
        print(f"Resuming from epoch {start_epoch}, step {global_step}")

    print(f"\nStarting training for {args.final_epochs} epochs...")
    print(f"Total expected steps: ~{args.final_epochs * len(train_loader):,}")

    for epoch in range(start_epoch, args.final_epochs):
        # 训练（记录每步 loss）
        train_loss, train_acc, global_step, all_step_losses = train_epoch(
            model, train_loader, criterion, optimizer, device,
            global_step=global_step, step_losses=all_step_losses
        )

        # 验证
        val_metrics, _, _, _ = evaluate(model, valid_loader, criterion, device)
        val_auc = val_metrics['roc_auc']

        # 记录历史
        train_history['loss'].append(train_loss)
        train_history['acc'].append(train_acc)
        val_history['loss'].append(val_metrics['loss'])
        val_history['acc'].append(val_metrics['accuracy'])
        val_history['auc'].append(val_auc)

        # 保存最佳模型
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model_weights.pth'))

        # 保存检查点（用于断点续训）
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_auc': best_val_auc,
            'train_history': train_history,
            'val_history': val_history,
            'all_step_losses': all_step_losses,
            'global_step': global_step,
        }, checkpoint_path)

        # 打印进度
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{args.final_epochs} | "
                  f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                  f"Val AUC: {val_auc:.4f} | "
                  f"Steps: {global_step:,}")

    print(f"\nTraining completed! Total steps: {global_step:,}")
    print(f"Best validation AUC: {best_val_auc:.4f}")

    # 加载最佳模型
    model.load_state_dict(torch.load(os.path.join(args.output_dir, 'best_model_weights.pth')))

    # ★ 生成 Nature 风格 Loss 曲线
    print("\nGenerating Nature-style loss curve...")
    generate_nature_loss_curve(all_step_losses, args.output_dir, label='c')

    # 同时保存 epoch 级曲线
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_history['loss'], label='Train')
    plt.plot(val_history['loss'], label='Validation')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.plot(val_history['auc'])
    plt.xlabel('Epoch'); plt.ylabel('Val AUC'); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'epoch_curves.png'), dpi=300)
    plt.savefig(os.path.join(args.output_dir, 'epoch_curves.pdf'))
    plt.savefig(os.path.join(args.output_dir, 'epoch_curves.svg'))
    plt.close()

    # 测试集评估
    test_metrics, test_labels, test_probs, test_preds = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Results: Acc={test_metrics['accuracy']:.4f}, AUC={test_metrics['roc_auc']:.4f}")

    # 保存结果
    results = {
        'best_params': best_params,
        'train_history': train_history,
        'val_history': val_history,
        'test_metrics': test_metrics,
        'step_losses': [[int(s), float(l)] for s, l in all_step_losses],
    }
    with open(os.path.join(args.output_dir, 'training_results.json'), 'w') as f:
        json.dump(results, f, indent=4)

    # 保存模型
    torch.save(model.state_dict(), os.path.join(args.output_dir, 'final_model.pth'))

    print(f"\nAll results saved to: {args.output_dir}/")
    print(f"  - nature_style_loss_curve.png (Nature style)")
    print(f"  - epoch_curves.png (Epoch level)")
    print(f"  - training_results.json (All data)")
    print(f"  - final_model.pth (Model weights)")

    return model

# ========== 主程序 ==========
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Transformer Final Training - Generate Nature Style Loss Curve')
    parser.add_argument('--train_data', type=str, default=(MODEL_DIR / 'sequence_splits/train.txt'))
    parser.add_argument('--valid_data', type=str, default=(MODEL_DIR / 'sequence_splits/validation.txt'))
    parser.add_argument('--test_data', type=str, default=(MODEL_DIR / 'sequence_splits/test.txt'))
    parser.add_argument('--aa_index_path', type=str, default=(MODEL_DIR / 'features/aaindex6.xlsx'))
    parser.add_argument('--output_dir', type=str, default=str(MODEL_DIR.parent / "runs/transformer_final_training"))
    parser.add_argument('--final_epochs', type=int, default=200, help='Training epochs')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ★ 硬编码最优参数（从网格搜索结果）
    BEST_PARAMS = {
        'embed_dim': 16,        # Transformer 嵌入维度（d_model = 16+20+6 = 42）
        'num_heads': 14,        # 42/14=3，维度兼容
        'num_layers': 2,
        'ff_dim': 128,
        'dropout': 0.1,
        'lr': 0.001,
        'weight_decay': 1e-4,
        'batch_size': 64,
    }

    print("Optimal hyperparameters:")
    for k, v in BEST_PARAMS.items():
        print(f"  {k}: {v}")

    model = train_final_model(BEST_PARAMS, args)
