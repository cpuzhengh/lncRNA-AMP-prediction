#!/usr/bin/env python3
"""
UMAP 模型置信度验证 - 增强版
功能：
  1. 提取 CNN 128维特征，UMAP 降维可视化
  2. 已知 AMPs 置信度椭圆
  3. 候选序列连续概率着色
  4. 可选 t-SNE 对比（补充材料）
  5. Nature 风格配色

用法：

"""

#!/usr/bin/env python3
"""
UMAP 模型置信度验证 - 完整修改版 v4
改进：
  1. 从 predictions.csv 自动选取不同概率区间的候选
  2. 去掉颜色条，离散颜色分级
  3. 去掉椭圆或只保留 1σ
  4. 候选和 non-AMPs 颜色明显区分
  5. 自动读取 predictions.csv 选取代表性样本
"""

from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
# ★ PDF/PS 导出设置：文字保持文本对象（不转曲），TrueType 嵌入，Illustrator 可编辑
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'  # SVG 文字保持文本对象，AI 可编辑
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

try:
    import umap
except ImportError:
    raise ImportError("请先安装 umap-learn: pip install umap-learn")

try:
    from sklearn.preprocessing import StandardScaler
except ImportError:
    raise ImportError("请先安装 scikit-learn: pip install scikit-learn")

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

# ========== 配色（候选和 non-AMPs 明显区分）==========
COLORS = {
    'known_amps': '#1f4e79',      # 深蓝
    'known_non': '#D2B48C',       # 浅棕（和候选的橙/红明显区分）
    'candidate_high': '#c44e52',   # 红（p≥0.9）
    'candidate_mid': '#f4a261',    # 橙（0.7≤p<0.9）
    'candidate_low': '#A9A9A9',    # 灰（0.5≤p<0.7）
    'candidate_very_low': '#CCCCCC', # 浅灰（p<0.5）
    'ellipse_edge': '#1f4e79',
    'ellipse_fill': '#1f4e79',
}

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

    return {
        'indices': torch.tensor([indices], dtype=torch.long),
        'blosum': torch.tensor([blosum_matrix], dtype=torch.float32),
        'aaindex': torch.tensor([aaindex_matrix], dtype=torch.float32),
    }

# ========== CNN 模型 ==========
class HybridCNN(nn.Module):
    def __init__(self, vocab_size, blosum_dim, aa_index_dim, 
                 embed_dim, dropout_rate, num_filters1, num_filters2, num_filters3):
        super(HybridCNN, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim

        self.conv1 = nn.Sequential(
            nn.Conv1d(total_feature_dim, num_filters1, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters1), nn.ReLU(), nn.Dropout(dropout_rate), nn.MaxPool1d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(num_filters1, num_filters2, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters2), nn.ReLU(), nn.Dropout(dropout_rate), nn.MaxPool1d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(num_filters2, num_filters3, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters3), nn.ReLU(), nn.Dropout(dropout_rate), nn.AdaptiveMaxPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(num_filters3, 128), nn.ReLU(), nn.Dropout(dropout_rate), nn.Linear(128, 2)
        )

    def forward(self, inputs):
        indices = inputs['indices']
        blosum = inputs['blosum']
        aaindex = inputs['aaindex']

        embed_out = self.embedding(indices)
        combined = torch.cat([embed_out, blosum, aaindex], dim=2).permute(0, 2, 1)

        x = self.conv1(combined)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# ========== Hook 提取特征 ==========
class FeatureExtractor:
    def __init__(self, model):
        self.features = None
        self.hook = model.classifier[0].register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        self.features = output.detach().cpu().numpy()

    def remove(self):
        self.hook.remove()

# ========== 批量特征提取 ==========
def extract_features_batch(model, sequences, aa_index_features, blosum_dim, aa_index_dim, device, batch_size=256):
    model.eval()
    features_list, probs_list = [], []

    extractor = FeatureExtractor(model)

    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch_seqs = sequences[i:i+batch_size]
            batch_inputs = []

            for seq in batch_seqs:
                inputs = encode_sequence(seq, aa_index_features, blosum_dim, aa_index_dim)
                batch_inputs.append({k: v for k, v in inputs.items()})

            merged = {
                'indices': torch.cat([b['indices'] for b in batch_inputs], dim=0).to(device),
                'blosum': torch.cat([b['blosum'] for b in batch_inputs], dim=0).to(device),
                'aaindex': torch.cat([b['aaindex'] for b in batch_inputs], dim=0).to(device),
            }

            logits = model(merged)
            probs = torch.softmax(logits, dim=1)[:, 1]

            features = extractor.features
            if features is not None:
                features_list.extend(features)

            probs_list.extend(probs.cpu().numpy())

            if (i // batch_size + 1) % 10 == 0:
                print(f"  Processed {min(i+batch_size, len(sequences))}/{len(sequences)} sequences...")

    extractor.remove()
    return np.array(features_list), np.array(probs_list)

# ========== 读取序列 ==========
def load_sequences(file_path, max_samples=None):
    sequences = []

    if file_path.endswith('.csv'):
        print(f"Reading CSV: {file_path}")
        df = pd.read_csv(file_path)
        print(f"  CSV shape: {df.shape}, Columns: {list(df.columns)}")

        seq_col = None
        for col in ['sequence', 'seq', 'peptide', 'Sequence', 'Seq', 'seqs', 'SEQUENCE']:
            if col in df.columns:
                seq_col = col
                print(f"  Found sequence column: '{col}'")
                break

        if seq_col is None:
            for col in df.columns:
                if df[col].dtype == object:
                    sample = str(df[col].dropna().iloc[0])
                    if len(sample) > 5 and any(c in 'ACDEFGHIKLMNPQRSTVWY' for c in sample):
                        seq_col = col
                        print(f"  Using column: '{col}'")
                        break

        if seq_col is None:
            raise ValueError(f"Cannot find sequence column in {file_path}")

        sequences = df[seq_col].dropna().astype(str).tolist()
    else:
        print(f"Reading TXT: {file_path}")
        with open(file_path, 'r') as f:
            for line in f:
                seq = line.strip()
                if seq and not seq.startswith('>'):
                    sequences.append(seq)

    sequences = [s for s in sequences if len(s) > 0 and not s.startswith('#')]
    print(f"  Total sequences loaded: {len(sequences)}")

    if max_samples and len(sequences) > max_samples:
        print(f"  Sampling {max_samples} from {len(sequences)} sequences")
        np.random.seed(42)
        indices = np.random.choice(len(sequences), max_samples, replace=False)
        sequences = [sequences[i] for i in indices]

    return sequences

# ========== ★ 从 predictions.csv 选取不同概率区间的候选 ==========
def select_candidates_from_predictions(predictions_csv, n_per_bin=15, seed=42):
    """
    从 predictions.csv 中按概率区间分层采样

    概率区间：
      - p ≥ 0.9: 高置信（红色）
      - 0.7 ≤ p < 0.9: 中高置信（橙色）
      - 0.5 ≤ p < 0.7: 中置信（灰色）
      - p < 0.5: 低置信（浅灰）

    n_per_bin: 每个区间最多选多少条（默认15条，避免图太乱）
    """
    df = pd.read_csv(predictions_csv)
    # 标准化列名：去除首尾空格，统一为首字母大写格式
    df.columns = df.columns.str.strip()
    rename_map = {}
    for col in df.columns:
        col_lower = col.lower()
        if col_lower == 'sequence' and col != 'Sequence':
            rename_map[col] = 'Sequence'
        elif col_lower == 'probability' and col != 'Probability':
            rename_map[col] = 'Probability'
        elif col_lower == 'prediction' and col != 'Prediction':
            rename_map[col] = 'Prediction'
        elif col_lower == 'class' and col != 'Class':
            rename_map[col] = 'Class'
    if rename_map:
        df = df.rename(columns=rename_map)
        print(f"  Standardized columns: {list(rename_map.keys())} -> {list(rename_map.values())}")
    print(f"\nReading predictions.csv: {df.shape[0]} total sequences")
    print(f"  Probability range: {df['Probability'].min():.3f} - {df['Probability'].max():.3f}")

    np.random.seed(seed)
    selected = []

    bins = [
        (0.9, 1.0, 'high', 'p≥0.9'),
        (0.7, 0.9, 'mid', '0.7≤p<0.9'),
        (0.5, 0.7, 'low', '0.5≤p<0.7'),
        (0.0, 0.5, 'very_low', 'p<0.5'),
    ]

    for low, high, level, label in bins:
        mask = (df['Probability'] >= low) & (df['Probability'] < high)
        subset = df[mask]

        if len(subset) == 0:
            print(f"  {label}: 0 sequences")
            continue

        n_select = min(n_per_bin, len(subset))
        if len(subset) > n_select:
            subset = subset.sample(n=n_select)

        print(f"  {label}: selected {n_select}/{len(subset)} sequences")

        for _, row in subset.iterrows():
            selected.append({
                'sequence': row['Sequence'],
                'probability': row['Probability'],
                'level': level,
                'label': label
            })

    print(f"\nTotal selected candidates: {len(selected)}")

    # ★★★ 调试打印：输出每个区间的序列和概率 ★★★
    print("\n=== DEBUG: Selected candidates by probability bin ===")
    for level, label in [('high', 'p≥0.9'), ('mid', '0.7≤p<0.9'), ('low', '0.5≤p<0.7'), ('very_low', 'p<0.5')]:
        level_items = [c for c in selected if c['level'] == level]
        print(f"\n  {label} (n={len(level_items)}):")
        for item in level_items[:5]:  # 只打印前5个
            print(f"    seq={item['sequence'][:20]}... prob={item['probability']:.4f}")
        if len(level_items) > 5:
            print(f"    ... and {len(level_items)-5} more")
    print("\n=== END DEBUG ===")

    return selected

# ========== 置信度椭圆 ==========
def confidence_ellipse(x, y, ax, n_std=2.0, facecolor='none', edgecolor='black', alpha=0.3, linewidth=1.5):
    if len(x) < 3:
        return

    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]) if cov[0, 0] * cov[1, 1] > 0 else 0

    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2,
                      facecolor=facecolor, edgecolor=edgecolor, alpha=alpha, linewidth=linewidth)

    scale_x = np.sqrt(cov[0, 0]) * n_std
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_x, mean_y = np.mean(x), np.mean(y)

    transf = transforms.Affine2D().rotate_deg(45).scale(scale_x, scale_y).translate(mean_x, mean_y)
    ellipse.set_transform(transf + ax.transData)
    ax.add_patch(ellipse)

# ========== ★ 修改：主图 - 离散颜色 + 无颜色条 + 可选椭圆 ==========
def plot_umap_main(embedding, labels, probs, candidate_levels, output_path, 
                   show_ellipse=True, title='UMAP: Model Confidence Validation'):
    """
    candidate_levels: list, 每个候选的级别 ('high', 'mid', 'low', 'very_low' 或 None)
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor('white')

    known_amp_mask = labels == 0
    candidate_mask = labels == 1
    known_non_mask = labels == 2 if 2 in labels else None

    # 1. 已知 non-AMPs（最底层，浅棕色，小点）
    if known_non_mask is not None and np.any(known_non_mask):
        ax.scatter(embedding[known_non_mask, 0], embedding[known_non_mask, 1],
                   c=COLORS['known_non'], s=6, alpha=0.15, edgecolors='none', 
                   label=f'Known non-AMPs (n={np.sum(known_non_mask)})', zorder=1)

    # 2. 已知 AMPs（中层，深蓝，半透明）
    if np.any(known_amp_mask):
        ax.scatter(embedding[known_amp_mask, 0], embedding[known_amp_mask, 1],
                   c=COLORS['known_amps'], s=10, alpha=0.2, edgecolors='none',
                   label=f'Known AMPs (n={np.sum(known_amp_mask)})', zorder=2)

        # ★ 可选椭圆（只保留 1σ）
        if show_ellipse:
            confidence_ellipse(embedding[known_amp_mask, 0], embedding[known_amp_mask, 1],
                              ax, n_std=1.0, facecolor=COLORS['ellipse_fill'], 
                              edgecolor=COLORS['ellipse_edge'], alpha=0.08, linewidth=1.5)

    # 3. ★ 候选序列（顶层，离散颜色，按概率分级）
    if np.any(candidate_mask):
        cand_emb = embedding[candidate_mask]

        # 按级别分组绘制（先定义配置）
        level_configs = [
            ('very_low', COLORS['candidate_very_low'], 15, 0.4, 'Candidates (p<0.5)'),
            ('low', COLORS['candidate_low'], 25, 0.6, 'Candidates (0.5≤p<0.7)'),
            ('mid', COLORS['candidate_mid'], 40, 0.8, 'Candidates (0.7≤p<0.9)'),
            ('high', COLORS['candidate_high'], 60, 0.9, 'Candidates (p≥0.9)'),
        ]

        # ★★★ 调试打印：输出每个区间的候选点坐标范围 ★★★
        print("\n=== DEBUG: Candidate coordinates in UMAP space ===")
        for level, color, size, alpha, label_template in level_configs:
            level_mask = np.array([l == level for l in candidate_levels])
            if np.any(level_mask):
                pts = cand_emb[level_mask]
                print(f"  {level}: n={np.sum(level_mask)} | "
                      f"x=[{pts[:,0].min():.3f}, {pts[:,0].max():.3f}] | "
                      f"y=[{pts[:,1].min():.3f}, {pts[:,1].max():.3f}] | "
                      f"center=({pts[:,0].mean():.3f}, {pts[:,1].mean():.3f})")
        print("=== END DEBUG ===\n")

        for level, color, size, alpha, label_template in level_configs:
            level_mask = np.array([l == level for l in candidate_levels])
            if np.any(level_mask):
                label = label_template + f', n={np.sum(level_mask)}'
                ax.scatter(cand_emb[level_mask, 0], cand_emb[level_mask, 1],
                           c=color, s=size, alpha=alpha, 
                           edgecolors='white' if level in ['mid', 'high'] else 'none',
                           linewidth=0.8 if level in ['mid', 'high'] else 0,
                           label=label, zorder=5 if level == 'high' else 4)

    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    ax.legend(loc='best', frameon=False, fontsize=9, markerscale=1.2)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.tick_params(axis='both', which='major', labelsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.svg'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Main UMAP plot saved: {output_path}")

# ========== 主程序 ==========
def main():
    import argparse
    parser = argparse.ArgumentParser(description='UMAP Confidence Validation - Stratified Candidates')
    parser.add_argument('--model_weights', type=str, required=True)
    parser.add_argument('--predictions_csv', type=str, required=True, 
                        help='predictions.csv 文件路径（包含所有候选的预测概率）')
    parser.add_argument('--known_amps', type=str, required=True)
    parser.add_argument('--known_non', type=str, default=None)
    parser.add_argument('--aa_index', type=str, default=(Path(__file__).resolve().parents[1] / '01_models_and_benchmarks/features/aaindex6.xlsx'))
    parser.add_argument('--output_dir', type=str, default='umap_results')
    parser.add_argument('--max_known', type=int, default=5000)
    parser.add_argument('--n_per_bin', type=int, default=15, 
                        help='每个概率区间选取的候选数量（默认15）')
    parser.add_argument('--show_ellipse', action='store_true', default=True,
                        help='显示置信度椭圆（默认开启，加 --no_show_ellipse 关闭）')
    parser.add_argument('--no_show_ellipse', action='store_true', dest='show_ellipse')

    parser.add_argument('--embed_dim', type=int, default=64)
    parser.add_argument('--dropout_rate', type=float, default=0.33)
    parser.add_argument('--num_filters1', type=int, default=128)
    parser.add_argument('--num_filters2', type=int, default=256)
    parser.add_argument('--num_filters3', type=int, default=256)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("="*60)
    print("UMAP Model Confidence Validation - Stratified Candidates")
    print("="*60)

    # 加载特征
    aa_index_features, aa_index_dim = load_aa_index_features(args.aa_index)
    blosum_dim = len(BLOSUM62['A'])

    # 加载模型
    print("\nLoading model...")
    model = HybridCNN(
        vocab_size=vocab_size, blosum_dim=blosum_dim, aa_index_dim=aa_index_dim,
        embed_dim=args.embed_dim, dropout_rate=args.dropout_rate,
        num_filters1=args.num_filters1, num_filters2=args.num_filters2,
        num_filters3=args.num_filters3
    ).to(device)

    try:
        state_dict = torch.load(args.model_weights, map_location=device, weights_only=True)
    except:
        state_dict = torch.load(args.model_weights, map_location=device, weights_only=False)

    model.load_state_dict(state_dict)
    model.eval()
    print("Model loaded successfully!")

    # ★ 从 predictions.csv 选取分层候选
    print("\n" + "="*60)
    selected_candidates = select_candidates_from_predictions(args.predictions_csv, n_per_bin=args.n_per_bin)

    if len(selected_candidates) == 0:
        raise ValueError("No candidates selected from predictions.csv!")

    candidate_seqs = [c['sequence'] for c in selected_candidates]
    candidate_levels = [c['level'] for c in selected_candidates]

    # 加载已知序列
    print("\nLoading known sequences...")
    known_amps = load_sequences(args.known_amps, max_samples=args.max_known)
    known_non = load_sequences(args.known_non, max_samples=args.max_known) if args.known_non else []

    print(f"\nSummary:")
    print(f"  Known AMPs: {len(known_amps)}")
    print(f"  Candidates (stratified): {len(candidate_seqs)}")
    print(f"    - p≥0.9: {sum(1 for l in candidate_levels if l=='high')}")
    print(f"    - 0.7≤p<0.9: {sum(1 for l in candidate_levels if l=='mid')}")
    print(f"    - 0.5≤p<0.7: {sum(1 for l in candidate_levels if l=='low')}")
    print(f"    - p<0.5: {sum(1 for l in candidate_levels if l=='very_low')}")
    print(f"  Known non-AMPs: {len(known_non)}")

    all_seqs = known_amps + candidate_seqs + known_non
    all_labels = [0]*len(known_amps) + [1]*len(candidate_seqs) + [2]*len(known_non)
    all_labels = np.array(all_labels)

    # 提取特征
    print(f"\nExtracting features for {len(all_seqs)} sequences...")
    features, probs = extract_features_batch(model, all_seqs, aa_index_features, blosum_dim, aa_index_dim, device)
    print(f"Feature shape: {features.shape}")

    if len(features) == 0:
        raise ValueError("No features extracted!")

    # ★★★ 最近邻距离分析 ★★★
    print("\n" + "="*60)
    print("Nearest Neighbor Distance Analysis (128-dim feature space)")
    print("="*60)

    from sklearn.metrics import pairwise_distances

    # 分离特征
    amp_features = features[all_labels == 0]
    cand_features = features[all_labels == 1]
    non_features = features[all_labels == 2] if 2 in all_labels else None

    # 1. 已知 AMP 类内平均距离（参考基准）
    if len(amp_features) > 1:
        # 采样1000个计算，避免内存爆炸
        n_sample = min(1000, len(amp_features))
        amp_sample = amp_features[np.random.choice(len(amp_features), n_sample, replace=False)]
        amp_intra_dists = pairwise_distances(amp_sample, metric='euclidean')
        # 取上三角（排除对角线0）
        triu_idx = np.triu_indices(n_sample, k=1)
        amp_intra_mean = np.mean(amp_intra_dists[triu_idx])
        amp_intra_std = np.std(amp_intra_dists[triu_idx])
        print(f"\n  Known AMP intra-class distance (n={n_sample}):")
        print(f"    Mean ± SD: {amp_intra_mean:.3f} ± {amp_intra_std:.3f}")

    # 2. 每个候选到最近已知 AMP 的距离
    if len(cand_features) > 0 and len(amp_features) > 0:
        print(f"\n  Candidate to nearest AMP distance (n={len(cand_features)} candidates):")
        cand_to_amp = pairwise_distances(cand_features, amp_features, metric='euclidean')
        cand_nearest_amp = np.min(cand_to_amp, axis=1)

        for level in ['very_low', 'low', 'mid', 'high']:
            level_mask = np.array([l == level for l in candidate_levels])
            if np.any(level_mask):
                level_dists = cand_nearest_amp[level_mask]
                print(f"    {level}: n={len(level_dists)} | "
                      f"min={level_dists.min():.3f} | max={level_dists.max():.3f} | "
                      f"mean={level_dists.mean():.3f} | median={np.median(level_dists):.3f}")

        # 判断：多少候选的最近邻距离 > AMP 类内平均距离
        far_threshold = amp_intra_mean
        n_far = np.sum(cand_nearest_amp > far_threshold)
        print(f"\n  Candidates with nearest AMP distance > AMP intra-mean ({far_threshold:.3f}): {n_far}/{len(cand_features)} ({100*n_far/len(cand_features):.1f}%)")

        # 3. 候选到最近 non-AMP 的距离（如果提供了non-AMP）
        if non_features is not None and len(non_features) > 0:
            print(f"\n  Candidate to nearest non-AMP distance:")
            cand_to_non = pairwise_distances(cand_features, non_features, metric='euclidean')
            cand_nearest_non = np.min(cand_to_non, axis=1)

            for level in ['very_low', 'low', 'mid', 'high']:
                level_mask = np.array([l == level for l in candidate_levels])
                if np.any(level_mask):
                    level_dists = cand_nearest_non[level_mask]
                    print(f"    {level}: mean={level_dists.mean():.3f} | median={np.median(level_dists):.3f}")

            # 4. 关键判断：候选离 AMP 更近还是离 non-AMP 更近？
            closer_to_amp = cand_nearest_amp < cand_nearest_non
            print(f"\n  Candidates closer to AMP than non-AMP: {np.sum(closer_to_amp)}/{len(cand_features)} ({100*np.sum(closer_to_amp)/len(cand_features):.1f}%)")

            for level in ['very_low', 'low', 'mid', 'high']:
                level_mask = np.array([l == level for l in candidate_levels])
                if np.any(level_mask):
                    n_closer = np.sum(closer_to_amp[level_mask])
                    n_total = np.sum(level_mask)
                    print(f"    {level}: {n_closer}/{n_total} ({100*n_closer/n_total:.1f}%)")

    # ★★★ 生成箱线图：候选到最近 AMP 的距离分布 ★★★
    print("\nGenerating boxplot of candidate-AMP distances...")
    fig_box, ax_box = plt.subplots(figsize=(8, 5))
    fig_box.patch.set_facecolor('white')

    box_data = []
    box_labels = []
    box_colors = []

    level_order = [('very_low', 'p<0.5', COLORS['candidate_very_low']),
                   ('low', '0.5≤p<0.7', COLORS['candidate_low']),
                   ('mid', '0.7≤p<0.9', COLORS['candidate_mid']),
                   ('high', 'p≥0.9', COLORS['candidate_high'])]

    for level, label, color in level_order:
        level_mask = np.array([l == level for l in candidate_levels])
        if np.any(level_mask) and len(cand_nearest_amp) > 0:
            box_data.append(cand_nearest_amp[level_mask])
            box_labels.append(f'{label}\n(n={np.sum(level_mask)})')
            box_colors.append(color)

    if box_data:
        bp = ax_box.boxplot(box_data, labels=box_labels, patch_artist=True, 
                            widths=0.6, showmeans=True, meanline=True,
                            medianprops=dict(color='black', linewidth=2),
                            meanprops=dict(color='red', linestyle='--', linewidth=1.5))

        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
            patch.set_edgecolor('black')
            patch.set_linewidth(1.2)

        # 添加 AMP 类内平均距离的参考线
        if len(amp_features) > 1:
            ax_box.axhline(y=amp_intra_mean, color='#1f4e79', linestyle='--', 
                          linewidth=2, alpha=0.7, label=f'AMP intra-class mean ({amp_intra_mean:.2f})')
            ax_box.axhspan(amp_intra_mean - amp_intra_std, amp_intra_mean + amp_intra_std, 
                          alpha=0.1, color='#1f4e79', label=f'AMP intra-class ±1σ')

        ax_box.set_ylabel('Distance to nearest known AMP (Euclidean)', fontsize=11)
        ax_box.set_title('Candidate Distance to Known AMPs in 128-dim Feature Space', 
                        fontsize=12, fontweight='bold', pad=15)
        ax_box.legend(loc='upper right', frameon=False, fontsize=9)

        # 设置Y轴范围：必须包含AMP类内均值参考线，同时让数据区域清晰
        if box_data and len(amp_features) > 1:
            # 方案A：Y轴上限设为 AMP 均值 + 1σ，参考线直接在图内（推荐）
            y_max = amp_intra_mean + amp_intra_std  # 约 29.1
            ax_box.set_ylim(0, y_max)

            # 方案B（备选）：如果审稿人觉得空白太多，取消上面两行，改用下面：
            # y_max = max(np.percentile(np.concatenate(box_data), 95) * 1.5, amp_intra_mean * 0.6)
            # ax_box.set_ylim(0, y_max)
            # 然后用 ax_box.annotate 在图外标注参考线位置
        elif box_data:
            all_dists = np.concatenate(box_data)
            ax_box.set_ylim(0, np.percentile(all_dists, 95) * 1.5)

        for spine in ax_box.spines.values():
            spine.set_linewidth(1.2)
        ax_box.tick_params(axis='both', which='major', labelsize=10)
        ax_box.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()
        boxplot_path = os.path.join(args.output_dir, 'distance_boxplot.png')
        plt.savefig(boxplot_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(boxplot_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
        plt.savefig(boxplot_path.replace('.png', '.svg'), bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Boxplot saved: {boxplot_path}")

    print("\n" + "="*60)

    # UMAP
    print("\nRunning UMAP...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, metric='euclidean')
    umap_embedding = reducer.fit_transform(features)

    # 绘制主图
    print("\nGenerating main UMAP plot...")
    plot_umap_main(umap_embedding, all_labels, probs, candidate_levels,
                   os.path.join(args.output_dir, 'umap_main.png'),
                   show_ellipse=args.show_ellipse)

    # 同时生成无椭圆版本（可选）
    if args.show_ellipse:
        print("\nGenerating version without ellipse...")
        plot_umap_main(umap_embedding, all_labels, probs, candidate_levels,
                       os.path.join(args.output_dir, 'umap_no_ellipse.png'),
                       show_ellipse=False, title='UMAP: Model Confidence Validation (No Ellipse)')

    print(f"\n✓ All results saved to: {args.output_dir}/")

if __name__ == '__main__':
    main()

