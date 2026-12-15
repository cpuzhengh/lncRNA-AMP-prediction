#!/usr/bin/env python3
"""
Transformer 注意力权重可视化
功能：
  1. 提取 Transformer 每层每头的自注意力权重矩阵
  2. 计算每个氨基酸位置的"被关注度"（incoming attention）
  3. 序列 Logo 风格的热图 + 注意力矩阵热图
  4. 与已知 AMP 保守基序（γ-core, RXXR 等）对比
v4 相对 v3 的关键修正（已实验确认：本模型训练脚本未使用 src_key_padding_mask，
grep 训练脚本无任何 padding_mask 输出）：
  - 预测概率：始终使用与训练一致的无 mask 前向 model(inputs)，
    图标题 p 值与 Transformer 预测脚本 / 预测 CSV 完全一致；
  - 注意力权重：单独的 masked 前向（key_padding_mask 屏蔽 X 填充位），仅用于可视化。
  v3 及更早版本在提取注意力时连同概率一起走 masked 前向，该前向为分布外操作，
  曾将 13-3（FWNLLLKKIRLLL）的概率从 >0.99999 错误压至 0.006。

功能：
  1. 提取 Transformer 每层每头的自注意力权重矩阵
  2. 计算每个氨基酸位置的"被关注度"（incoming attention）
  3. 序列 Logo 风格的热图 + 注意力矩阵热图
  4. 与已知 AMP 保守基序（γ-core, RXXR 等）对比

  
命令行参数见 --help。项目输入与输出说明见仓库根目录 REPRODUCING.md。

输入文件格式：
  - TXT: 每行一个氨基酸序列（如 ASGRAARRHHDSC）
  - CSV: 自动识别 sequence/seq/peptide 列
"""

from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import math
import re
import matplotlib.pyplot as plt
# ★ PDF/PS 导出设置：文字保持文本对象（不转曲），TrueType 嵌入，Illustrator 可编辑
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'  # SVG 文字保持文本对象，AI 可编辑
from matplotlib.colors import LinearSegmentedColormap

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ========== BLOSUM62 ==========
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

# ========== 加载 AAIndex ==========
def load_aa_index_features(file_path=(Path(__file__).resolve().parents[1] / '01_models_and_benchmarks/features/aaindex6.xlsx')):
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
    return feature_dict, len(mean_features)

# ========== 序列编码 ==========
def encode_sequence(seq, aa_index_features, blosum_dim, aa_index_dim):
    indices = []
    blosum_matrix = np.zeros((50, blosum_dim))
    aaindex_matrix = np.zeros((50, aa_index_dim))
    actual_len = min(len(seq), 50)

    for i, aa in enumerate(seq[:50]):
        idx_val = aa_to_idx.get(aa, aa_to_idx['X'])
        indices.append(idx_val)
        blosum_matrix[i] = BLOSUM62.get(aa, BLOSUM62['X'])
        aaindex_matrix[i] = aa_index_features.get(aa, aa_index_features['X'])

    if len(seq) < 50:
        for i in range(len(seq), 50):
            indices.append(aa_to_idx['X'])
            blosum_matrix[i] = BLOSUM62['X']
            aaindex_matrix[i] = aa_index_features['X']
    else:
        indices = indices[:50]

    pad_mask = torch.zeros(50, dtype=torch.bool)
    pad_mask[actual_len:] = True  # True = 填充位（key_padding_mask 语义）

    return {
        'indices': torch.tensor([indices], dtype=torch.long),
        'blosum': torch.tensor([blosum_matrix], dtype=torch.float32),
        'aaindex': torch.tensor([aaindex_matrix], dtype=torch.float32),
    }, actual_len, pad_mask

# ========== Transformer 组件（复刻训练脚本） ==========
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

class AttentionPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 64), nn.Tanh(), nn.Linear(64, 1)
        )
    def forward(self, x):
        weights = torch.softmax(self.attention(x), dim=1)
        return torch.sum(weights * x, dim=1)

class HybridTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, blosum_dim, aa_index_dim,
                 num_heads=14, ff_dim=128, num_layers=2, dropout=0.1):
        super(HybridTransformer, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim

        self.feature_fusion = nn.Sequential(
            nn.Linear(total_feature_dim, total_feature_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.pos_encoder = PositionalEncoding(total_feature_dim, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=total_feature_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.pool = AttentionPooling(total_feature_dim)
        self.classifier = nn.Sequential(
            nn.Linear(total_feature_dim, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 2)
        )

    def forward(self, inputs, return_attention=False, src_key_padding_mask=None):
        # src_key_padding_mask: (batch, seq_len) 布尔张量，True 表示填充位
        indices = inputs['indices']
        blosum = inputs['blosum']
        aaindex = inputs['aaindex']

        embed_out = self.embedding(indices)
        combined = torch.cat([embed_out, blosum, aaindex], dim=2)

        if combined.size(2) != self.feature_fusion[0].in_features:
            combined = nn.Linear(combined.size(2), self.feature_fusion[0].in_features).to(combined.device)(combined)

        fused = self.feature_fusion(combined)
        fused = self.pos_encoder(fused)

        if return_attention:
            # 手动遍历每层，提取注意力权重
            attn_weights_list = []
            x = fused
            for layer in self.transformer.layers:
                # 复制 TransformerEncoderLayer 的 forward 逻辑
                if layer.norm_first:
                    src = layer.norm1(x)
                    attn_output, attn_weights = layer.self_attn(src, src, src,
                        key_padding_mask=src_key_padding_mask,
                        need_weights=True, average_attn_weights=False)
                    x = x + layer.dropout1(attn_output)
                    x = x + layer._ff_block(layer.norm2(x))
                else:
                    attn_output, attn_weights = layer.self_attn(x, x, x,
                        key_padding_mask=src_key_padding_mask,
                        need_weights=True, average_attn_weights=False)
                    x = layer.norm1(x + layer.dropout1(attn_output))
                    x = layer.norm2(x + layer._ff_block(x))
                attn_weights_list.append(attn_weights)
            transformer_out = x
        else:
            transformer_out = self.transformer(fused, src_key_padding_mask=src_key_padding_mask)

        pooled = self.pool(transformer_out)
        logits = self.classifier(pooled)

        if return_attention:
            return logits, attn_weights_list
        return logits

# ========== 已知 AMP 基序模式 ==========
AMP_MOTIFS = {
    'γ-core': r'G[A-Z]{3}G',
    'RXXR': r'R[A-Z]{2}R',
    'KK/KR': r'K[K|R]',
    'Pro-rich': r'P{2,}',
    'Cysteine': r'C',
    'Amphipathic': r'[VLIFW]{3,}[KR]{2,}',  # 简化模式
}

def find_motifs(sequence):
    """查找序列中的已知 AMP 基序"""
    results = {}
    for motif_name, pattern in AMP_MOTIFS.items():
        matches = []
        for m in re.finditer(pattern, sequence):
            matches.append((m.start(), m.end(), m.group()))
        if matches:
            results[motif_name] = matches
    return results

# ========== 可视化函数 ==========
def plot_position_importance(sequence, importance, motifs, output_path, title_suffix=""):
    """
    绘制每个位置的注意力重要性（柱状图 + 基序标注）
    importance: (actual_len,) 每个位置的被关注度
    """
    actual_len = len(sequence)
    importance = importance[:actual_len]

    fig, ax = plt.subplots(figsize=(actual_len * 0.6 + 2, 4))
    fig.patch.set_facecolor('white')

    # 归一化
    imp_norm = (importance - importance.min()) / (importance.max() - importance.min() + 1e-8)

    # 绘制柱状图
    colors = plt.cm.Reds(imp_norm)
    for i, (aa, imp, color) in enumerate(zip(sequence, imp_norm, colors)):
        ax.bar(i, imp, color=color, width=0.8, edgecolor='black', linewidth=0.3)
        ax.text(i, imp + 0.03, aa, ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 标注基序位置
    motif_colors = {'γ-core': '#c44e52', 'RXXR': '#4c72b0', 'KK/KR': '#55a868', 
                    'Pro-rich': '#f4a261', 'Cysteine': '#8c8c8c', 'Amphipathic': '#9370DB'}
    y_offset = 1.15
    for motif_name, matches in motifs.items():
        color = motif_colors.get(motif_name, 'gray')
        for start, end, seq in matches:
            ax.axvspan(start - 0.4, end - 0.6, alpha=0.2, color=color, zorder=0)
            ax.text((start + end - 1) / 2, y_offset, motif_name, 
                   ha='center', va='bottom', fontsize=7, color=color, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=color, alpha=0.8))
            y_offset += 0.12

    ax.set_xlim(-0.5, actual_len - 0.5)
    ax.set_ylim(0, min(y_offset + 0.2, 1.5))
    ax.set_xlabel('Amino Acid Position', fontsize=11)
    ax.set_ylabel('Attention Importance', fontsize=11)
    ax.set_title(f'Transformer Attention Weight Distribution {title_suffix}', 
                fontsize=12, fontweight='bold', pad=15)
    ax.set_xticks(range(actual_len))
    ax.set_xticklabels([str(i+1) for i in range(actual_len)], fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.svg'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Position importance plot saved: {output_path}")

def plot_attention_heatmap(sequence, attn_matrix, output_path, title_suffix=""):
    """
    绘制注意力矩阵热图 (seq_len x seq_len)
    attn_matrix: (actual_len, actual_len)
    """
    actual_len = len(sequence)
    attn_matrix = attn_matrix[:actual_len, :actual_len]

    fig, ax = plt.subplots(figsize=(actual_len * 0.5 + 1, actual_len * 0.5 + 1))
    fig.patch.set_facecolor('white')

    # ★ 用 pcolormesh 代替 imshow：PDF 中导出为矢量色块，Illustrator 里每个格子都可编辑
    im = ax.pcolormesh(np.arange(actual_len+1)-0.5, np.arange(actual_len+1)-0.5,
                       attn_matrix, cmap='YlOrRd', vmin=0, edgecolors='none')

    # 设置刻度标签
    ax.set_xticks(range(actual_len))
    ax.set_yticks(range(actual_len))
    ax.set_xticklabels([f'{i+1}\n{aa}' for i, aa in enumerate(sequence)], fontsize=7)
    ax.set_yticklabels([f'{i+1}\n{aa}' for i, aa in enumerate(sequence)], fontsize=7)

    plt.colorbar(im, ax=ax, label='Attention Weight', shrink=0.8)
    ax.set_title(f'Attention Matrix Heatmap {title_suffix}', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Key Position', fontsize=10)
    ax.set_ylabel('Query Position', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.svg'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Attention heatmap saved: {output_path}")

# ========== 主分析函数 ==========
def analyze_sequence_attention(model, sequence, aa_index_features, blosum_dim, aa_index_dim,
                                device, output_dir, seq_idx=0, item_level='unknown', item_label='',
                                use_mask=True):
    """对单个序列进行注意力分析"""
    inputs, actual_len, pad_mask = encode_sequence(sequence, aa_index_features, blosum_dim, aa_index_dim)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    pad_mask = pad_mask.unsqueeze(0).to(device)  # (1, 50)

    model.eval()
    level_tag = item_level if item_level else 'unknown'

    with torch.no_grad():
        # v4解耦：概率用与训练一致的无mask前向（训练未使用padding mask；
        # masked前向为分布外操作，曾将13-3 FWNLLLKKIRLLL的概率压至0.006）
        logits_prob = model(inputs)
        prob = torch.softmax(logits_prob, dim=1)[0, 1].cpu().item()

        # 注意力：单独masked前向，仅用于权重可视化（屏蔽X填充位）
        _, attn_weights_list = model(inputs, return_attention=True,
                                     src_key_padding_mask=pad_mask if use_mask else None)

    # attn_weights_list: list of (1, num_heads, 50, 50)
    n_layers = len(attn_weights_list)
    n_heads = attn_weights_list[0].shape[1]

    # 合并所有层和头的注意力：取平均
    all_attn = torch.stack([aw for aw in attn_weights_list])  # (n_layers, 1, n_heads, 50, 50)
    mean_attn = all_attn.mean(dim=(0, 2)).squeeze(0).cpu().numpy()  # (50, 50)

    # 计算每个位置的"被关注度"（incoming attention）：对行求和
    position_importance = mean_attn[:actual_len, :actual_len].sum(axis=0)  # (actual_len,)

    # 查找基序
    motifs = find_motifs(sequence)

    # 打印分析结果
    print(f"\n  Sequence {seq_idx} [{item_level}]: {sequence}")
    print(f"    Length: {actual_len} | Predicted probability: {prob:.4f} | Level: {item_label}")
    print(f"    Position importance range: [{position_importance.min():.3f}, {position_importance.max():.3f}]")
    print(f"    Top-3 important positions: ", end="")
    top3_idx = np.argsort(position_importance)[-3:][::-1]
    for idx in top3_idx:
        print(f"{idx+1}({sequence[idx]})={position_importance[idx]:.3f} ", end="")
    print()
    if motifs:
        print(f"    Detected motifs: {list(motifs.keys())}")

    # 绘图
    safe_seq = sequence[:15]  # 用于文件名，缩短避免过长
    plot_position_importance(
        sequence, position_importance, motifs,
        os.path.join(output_dir, f'seq{seq_idx}_{level_tag}_{safe_seq}_position_importance.png'),
        title_suffix=f'(p={prob:.3f})'
    )
    plot_attention_heatmap(
        sequence, mean_attn,
        os.path.join(output_dir, f'seq{seq_idx}_{level_tag}_{safe_seq}_attention_matrix.png'),
        title_suffix=f'(p={prob:.3f})'
    )

    return {
        'sequence': sequence,
        'probability': prob,
        'position_importance': position_importance,
        'motifs': motifs,
        'top3_positions': [(int(i), sequence[i], float(position_importance[i])) for i in top3_idx]
    }

# ========== 从预测文件自动分层选择序列 ==========
def select_sequences_from_predictions(predictions_csv, n_per_bin=None, seed=42):
    """
    从预测文件中按概率区间分层选择序列用于注意力分析

    默认选择策略（共12条）：
      - p≥0.9: 5条（高置信，重点分析）
      - 0.7≤p<0.9: 3条（中高置信）
      - 0.5≤p<0.7: 2条（中置信）
      - p<0.5: 2条（低置信，阴性对照）
    """
    if n_per_bin is None:
        n_per_bin = {'high': 5, 'mid': 3, 'low': 2, 'very_low': 2}

    df = pd.read_csv(predictions_csv)
    df.columns = df.columns.str.strip()

    # 自动识别列名
    col_mapping = {}
    for col in df.columns:
        col_lower = col.lower()
        if col_lower in ['sequence', 'seq', 'peptide']:
            col_mapping['sequence'] = col
        elif col_lower in ['probability', 'probability_positive', 'prob', 'prob_positive', 'probability_1', 'prob_1']:
            col_mapping['probability'] = col

    if 'sequence' not in col_mapping or 'probability' not in col_mapping:
        raise ValueError(f"Cannot find required columns. Available: {list(df.columns)}")

    seq_col = col_mapping['sequence']
    prob_col = col_mapping['probability']

    print(f"\nReading predictions: {df.shape[0]} total sequences")
    print(f"  Probability range: {df[prob_col].min():.3f} - {df[prob_col].max():.3f}")

    np.random.seed(seed)
    selected = []

    bins = [
        (0.9, 1.0, 'high', 'p≥0.9', n_per_bin.get('high', 5)),
        (0.7, 0.9, 'mid', '0.7≤p<0.9', n_per_bin.get('mid', 3)),
        (0.5, 0.7, 'low', '0.5≤p<0.7', n_per_bin.get('low', 2)),
        (0.0, 0.5, 'very_low', 'p<0.5', n_per_bin.get('very_low', 2)),
    ]

    for low, high, level, label, n_select in bins:
        mask = (df[prob_col] >= low) & (df[prob_col] < high)
        subset = df[mask]

        if len(subset) == 0:
            print(f"  {label}: 0 sequences")
            continue

        n = min(n_select, len(subset))
        if len(subset) > n:
            subset = subset.sample(n=n)

        print(f"  {label}: selected {n}/{len(subset)} sequences")

        for _, row in subset.iterrows():
            selected.append({
                'sequence': row[seq_col],
                'probability': row[prob_col],
                'level': level,
                'label': label
            })

    print(f"\nTotal selected for attention analysis: {len(selected)}")
    return selected

def load_known_amps(file_path, n_samples=3, seed=42):
    """加载已知AMP作为阳性对照"""
    sequences = []
    with open(file_path, 'r') as f:
        for line in f:
            seq = line.strip()
            if seq and not seq.startswith('>'):
                sequences.append(seq)

    sequences = [s for s in sequences if len(s) > 0 and not s.startswith('#')]

    if n_samples and len(sequences) > n_samples:
        np.random.seed(seed)
        indices = np.random.choice(len(sequences), n_samples, replace=False)
        sequences = [sequences[i] for i in indices]

    print(f"Loaded {len(sequences)} known AMPs as positive controls")
    return [{'sequence': s, 'probability': 1.0, 'level': 'known_amp', 'label': 'Known AMP'} for s in sequences]

# ========== 主程序 ==========
def main():
    import argparse
    parser = argparse.ArgumentParser(description='Transformer Attention Weight Visualization')
    parser.add_argument('--model_weights', type=str, required=True, help='Transformer模型权重文件')
    parser.add_argument('--predictions_csv', type=str, required=True, help='Transformer预测结果CSV文件')
    parser.add_argument('--aa_index', type=str, default=(Path(__file__).resolve().parents[1] / '01_models_and_benchmarks/features/aaindex6.xlsx'))
    parser.add_argument('--output_dir', type=str, default='attention_results')

    # Transformer 参数（默认值与训练脚本一致）
    parser.add_argument('--embed_dim', type=int, default=16)
    parser.add_argument('--num_heads', type=int, default=14)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--ff_dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--known_amps', type=str, default=None, help='已知AMP文件路径（可选，作为阳性对照）')
    parser.add_argument('--custom_seqs', type=str, default=None,
                        help='逗号分隔的指定序列（如先导肽13-3/13-4/13-9），将优先分析并置于结果列表最前')
    parser.add_argument('--custom_label', type=str, default='Lead',
                        help='指定序列的标签前缀（默认Lead，输出level为lead，图中显示为"Lead N"）')
    parser.add_argument('--no_padding_mask', action='store_true',
                        help='禁用注意力提取时的padding mask（概率计算永远不用mask、与训练一致；'
                             '本开关只影响注意力可视化，默认masked提取以屏蔽X填充位）')
    parser.add_argument('--n_high', type=int, default=5, help='p≥0.9区间选择数量（默认5）')
    parser.add_argument('--n_mid', type=int, default=3, help='0.7≤p<0.9区间选择数量（默认3）')
    parser.add_argument('--n_low', type=int, default=2, help='0.5≤p<0.7区间选择数量（默认2）')
    parser.add_argument('--n_very_low', type=int, default=2, help='p<0.5区间选择数量（默认2）')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("="*60)
    print("Transformer Attention Weight Visualization")
    print("="*60)

    # 加载特征
    aa_index_features, aa_index_dim = load_aa_index_features(args.aa_index)
    blosum_dim = len(BLOSUM62['A'])

    # 加载模型
    print("\nLoading model...")
    model = HybridTransformer(
        vocab_size=vocab_size, embed_dim=args.embed_dim,
        blosum_dim=blosum_dim, aa_index_dim=aa_index_dim,
        num_heads=args.num_heads, ff_dim=args.ff_dim,
        num_layers=args.num_layers, dropout=args.dropout
    ).to(device)

    checkpoint = torch.load(args.model_weights, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    print("Model loaded successfully!")

    # 从预测文件自动选择序列
    print("\n" + "="*60)
    print("Selecting sequences from predictions...")
    print("="*60)
    n_per_bin = {
        'high': args.n_high,
        'mid': args.n_mid,
        'low': args.n_low,
        'very_low': args.n_very_low
    }
    selected_candidates = select_sequences_from_predictions(args.predictions_csv, n_per_bin=n_per_bin)

    # 如果提供了已知AMP文件，添加阳性对照
    known_amp_controls = []
    if args.known_amps:
        known_amp_controls = load_known_amps(args.known_amps, n_samples=3)

    # 显式指定的序列（先导肽等），置于分析列表最前，保证一定被分析
    custom_items = []
    if args.custom_seqs:
        for i, s in enumerate(args.custom_seqs.split(',')):
            s = s.strip().upper()
            if s and set(s) <= set(AMINO_ACIDS):
                custom_items.append({
                    'sequence': s,
                    'probability': np.nan,
                    'level': 'lead',
                    'label': f'{args.custom_label} {i+1}'
                })
            elif s:
                print(f"  [警告] 跳过含非标准氨基酸的序列: {s}")
        print(f"\n显式指定序列: {len(custom_items)} 条（level=lead，优先分析）")

    # 合并所有待分析序列
    all_sequences = custom_items + selected_candidates + known_amp_controls

    # 批量分析
    print("\n" + "="*60)
    print("Analyzing attention weights...")
    print("="*60)

    all_results = []
    for i, item in enumerate(all_sequences):
        seq = item['sequence']
        result = analyze_sequence_attention(
            model, seq, aa_index_features, blosum_dim, aa_index_dim,
            device, args.output_dir, seq_idx=i,
            item_level=item['level'], item_label=item['label'],
            use_mask=not args.no_padding_mask
        )
        result['level'] = item['level']
        result['label'] = item['label']
        all_results.append(result)

    # 保存汇总结果（转换 numpy 数组为 list）
    summary_path = os.path.join(args.output_dir, 'attention_summary.json')
    import json

    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.float32) or isinstance(obj, np.float64):
            return float(obj)
        if isinstance(obj, np.int64) or isinstance(obj, np.int32):
            return int(obj)
        return obj

    serializable_results = []
    for result in all_results:
        serializable_result = {}
        for key, value in result.items():
            serializable_result[key] = convert_to_serializable(value)
        serializable_results.append(serializable_result)

    with open(summary_path, 'w') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)

    print(f"\n✓ All results saved to: {args.output_dir}/")
    print(f"  Summary: {summary_path}")
    print(f"  Total sequences analyzed: {len(all_results)}")

if __name__ == '__main__':
    main()