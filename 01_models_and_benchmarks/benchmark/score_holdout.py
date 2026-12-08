# -*- coding: utf-8 -*-
"""Score the labelled manuscript holdout using the two model checkpoints. See --help for input and output options."""

import argparse
import math
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
# ★ 字体：Arial 优先，缺失时回退 Liberation Sans（与 Arial 度量一致）
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
# ★ PDF/PS 导出设置：文字保持文本对象（不转曲），TrueType 嵌入，Illustrator 可编辑
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'  # SVG 文字保持文本对象，AI 可编辑

# ============================ 路径配置区 ============================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = Path(__file__).resolve().parents[1]
TEST_FILE = MODEL_DIR / "sequence_splits/test.txt"
OUT_CSV = MODEL_DIR.parent / "runs/benchmark/test_predictions.csv"          # 输出文件
CKPT_CNN = MODEL_DIR / "cnn/best_model_weights.pth"
CKPT_TRANSFORMER = MODEL_DIR / "transformer/best_hybrid_transformer_model.pth"
AAINDEX_XLSX = MODEL_DIR / "features/aaindex6.xlsx"
FINAL_JSON = MODEL_DIR / "cnn/final_model_results.json"
# Transformer 注意力头数：无法从权重文件推断（不影响权重形状），
# 请核对训练脚本（贝叶斯调参脚本里应有硬编码最优值）。与训练不一致会导致预测结果错误。
TRANSFORMER_NUM_HEADS = 6
# ===================================================================

AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWYX'
aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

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
    'X': [0] * 20,
}
BLOSUM_DIM = len(BLOSUM62['A'])

MAX_LEN = 50
EMBED_DIM = 16
VOCAB_SIZE = len(AMINO_ACIDS)


def file_md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()[:12]


# ---------------- AAIndex 特征（与训练脚本一致） ----------------
def load_aa_index_features(file_path):
    aa_index_df = pd.read_excel(file_path)
    if 'Name' not in aa_index_df.columns:
        raise ValueError("AAIndex文件必须包含'Name'列")
    feature_dict = {}
    for _, row in aa_index_df.iterrows():
        aa = row['Name']
        features = [val for col, val in row.items()
                    if col != 'Name' and isinstance(val, (int, float))]
        feature_dict[aa] = features
    all_features = np.array(list(feature_dict.values()))
    feature_dict['X'] = np.mean(all_features, axis=0).tolist()
    print(f"Loaded AAIndex features for {len(feature_dict)} amino acids, "
          f"dim = {len(feature_dict['X'])}")
    return feature_dict, len(feature_dict['X'])


# ---------------- 序列编码（逐行复刻 HybridFeatureDataset.__getitem__） ----------------
# 注意：训练时小写字母不在 aa_to_idx 中，会被映射为 'X'，此处保持一致
def encode_sequence(seq, aa_index_features, aa_index_dim):
    indices = []
    blosum_matrix = np.zeros((MAX_LEN, BLOSUM_DIM), dtype=np.float32)
    aaindex_matrix = np.zeros((MAX_LEN, aa_index_dim), dtype=np.float32)

    for i, aa in enumerate(seq[:MAX_LEN]):
        indices.append(aa_to_idx.get(aa, aa_to_idx['X']))
        blosum_matrix[i] = BLOSUM62.get(aa, BLOSUM62['X'])
        aaindex_matrix[i] = aa_index_features.get(aa, aa_index_features['X'])

    if len(seq) < MAX_LEN:
        for i in range(len(seq), MAX_LEN):
            indices.append(aa_to_idx['X'])
            blosum_matrix[i] = BLOSUM62['X']
            aaindex_matrix[i] = aa_index_features['X']
    else:
        indices = indices[:MAX_LEN]

    return {
        'indices': torch.tensor(indices, dtype=torch.long),
        'blosum': torch.from_numpy(blosum_matrix),
        'aaindex': torch.from_numpy(aaindex_matrix),
    }


# ============================ 模型定义 ============================
class HybridCNN(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, blosum_dim=BLOSUM_DIM,
                 aa_index_dim=6, embed_dim=EMBED_DIM,
                 num_filters1=64, num_filters2=128, num_filters3=256,
                 dropout_rate=0.5, block_order="bn_first", pool3="adaptive"):
        super(HybridCNN, self).__init__()
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        def block(cin, cout, tail=None):
            layers = [nn.Conv1d(cin, cout, 3, padding=1)]
            if block_order == "bn_first":      # Conv->BN->ReLU->Dropout->Pool
                layers += [nn.BatchNorm1d(cout), nn.ReLU(), nn.Dropout(dropout_rate)]
            else:                              # Conv->ReLU->BN->Pool
                layers += [nn.ReLU(), nn.BatchNorm1d(cout)]
            if tail is not None:
                layers.append(tail)
            return nn.Sequential(*layers)

        self.conv1 = block(total_feature_dim, num_filters1, nn.MaxPool1d(2))
        self.conv2 = block(num_filters1, num_filters2, nn.MaxPool1d(2))
        tail3 = nn.AdaptiveMaxPool1d(1) if pool3 == "adaptive" else nn.MaxPool1d(2)
        self.conv3 = block(num_filters2, num_filters3, tail3)
        flat_dim = num_filters3 if pool3 == "adaptive" else num_filters3 * (MAX_LEN // 4)
        self.classifier = nn.Sequential(nn.Linear(flat_dim, 128), nn.ReLU(),
                                        nn.Dropout(dropout_rate), nn.Linear(128, 2))

    def forward(self, inputs):
        embed_out = self.embedding(inputs['indices'])
        combined = torch.cat([embed_out, inputs['blosum'], inputs['aaindex']], dim=2)
        x = combined.permute(0, 2, 1)
        x = self.conv3(self.conv2(self.conv1(x)))
        return self.classifier(x.view(x.size(0), -1))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=MAX_LEN):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class AttentionPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(embed_dim, 64), nn.Tanh(),
                                       nn.Linear(64, 1))

    def forward(self, x):
        weights = torch.softmax(self.attention(x), dim=1)
        return torch.sum(weights * x, dim=1)


class HybridTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM,
                 blosum_dim=BLOSUM_DIM, aa_index_dim=6,
                 num_heads=6, ff_dim=256, num_layers=3, dropout=0.2):
        super(HybridTransformer, self).__init__()
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.feature_fusion = nn.Sequential(nn.Linear(total_feature_dim, total_feature_dim),
                                            nn.ReLU(), nn.Dropout(dropout))
        self.pos_encoder = PositionalEncoding(total_feature_dim, dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=total_feature_dim,
                                                   nhead=num_heads, dim_feedforward=ff_dim,
                                                   dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.pool = AttentionPooling(total_feature_dim)
        self.classifier = nn.Sequential(nn.Linear(total_feature_dim, 128), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(128, 64), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(64, 2))

    def forward(self, inputs):
        embed_out = self.embedding(inputs['indices'])
        combined = torch.cat([embed_out, inputs['blosum'], inputs['aaindex']], dim=2)
        fused = self.pos_encoder(self.feature_fusion(combined))
        return self.classifier(self.pool(self.transformer(fused)))


# ============================ 加载与推理 ============================
def extract_state_dict(ckpt):
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        print(f"  checkpoint 外层为字典 (epoch={ckpt.get('epoch')}, "
              f"val_auc={ckpt.get('val_auc')})")
        return ckpt['model_state_dict']
    return ckpt


def normalize_state_dict(state):
    if any(k.startswith("module.") for k in state):
        print("  检测到多卡训练前缀，已自动去除 'module.'")
        return {k[len("module."):]: v for k, v in state.items()}
    return state


def diagnose_state(state, ckpt):
    print("\n!!! 无法识别的权重结构，诊断信息如下：")
    if isinstance(ckpt, dict):
        print("  外层 keys:", list(ckpt.keys()))
    ks = list(state.keys())
    print(f"  权重 key 数量: {len(ks)}，前 25 个:")
    for k in ks[:25]:
        v = state[k]
        print("   ", k, tuple(v.shape) if hasattr(v, "shape") else type(v))


def infer_cnn_config(state, aa_index_dim):
    cfg = dict(
        embed_dim=int(state["embedding.weight"].shape[1]),
        num_filters1=int(state["conv1.0.weight"].shape[0]),
        num_filters2=int(state["conv2.0.weight"].shape[0]),
        num_filters3=int(state["conv3.0.weight"].shape[0]),
        block_order="bn_first" if "conv1.1.running_mean" in state else "relu_first",
        pool3="adaptive" if int(state["classifier.0.weight"].shape[1])
                            == int(state["conv3.0.weight"].shape[0]) else "max",
    )
    expect_in = cfg["embed_dim"] + BLOSUM_DIM + aa_index_dim
    actual_in = int(state["conv1.0.weight"].shape[1])
    if actual_in != expect_in:
        raise ValueError(f"输入维度对不上: conv1 期望 {expect_in} "
                         f"(embed {cfg['embed_dim']} + BLOSUM {BLOSUM_DIM} + "
                         f"AAIndex {aa_index_dim})，实际 {actual_in} —— "
                         f"请确认 AAIndex 特征文件与训练时一致")
    return cfg


def load_cnn(path, aa_index_dim):
    print(f"  权重文件 MD5: {file_md5(path)}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    state = normalize_state_dict(extract_state_dict(ckpt))
    if "conv1.0.weight" not in state:
        diagnose_state(state, ckpt)
        raise RuntimeError(
            "该文件不含 CNN 权重（没有 conv1.0.weight）。请检查 CKPT_CNN 路径是否填错。")
    cfg = infer_cnn_config(state, aa_index_dim)
    print(f"  从 checkpoint 推断 CNN 结构: embed={cfg['embed_dim']}, "
          f"filters={cfg['num_filters1']}/{cfg['num_filters2']}/{cfg['num_filters3']}, "
          f"order={cfg['block_order']}, pool3={cfg['pool3']}")
    model = HybridCNN(aa_index_dim=aa_index_dim, **cfg).to(DEVICE)
    model.load_state_dict(state, strict=True)
    print("  CNN 权重加载成功 (strict=True)")
    model.eval()
    return model


def infer_transformer_config(state, aa_index_dim):
    embed_dim = int(state["embedding.weight"].shape[1])
    d_model = int(state["transformer.layers.0.self_attn.in_proj_weight"].shape[1])
    ff_dim = int(state["transformer.layers.0.linear1.weight"].shape[0])
    layer_ids = [int(k.split(".")[2]) for k in state
                 if k.startswith("transformer.layers.")
                 and k.split(".")[3] == "self_attn"]
    num_layers = max(layer_ids) + 1
    expect = embed_dim + BLOSUM_DIM + aa_index_dim
    if d_model != expect:
        raise ValueError(f"特征维度对不上: 模型 d_model={d_model}，期望 {expect} "
                         f"(embed {embed_dim} + BLOSUM {BLOSUM_DIM} + AAIndex {aa_index_dim})"
                         f" —— 请确认 AAIndex 特征文件与训练时一致")
    return embed_dim, ff_dim, num_layers


def load_transformer(path, aa_index_dim):
    print(f"  权重文件 MD5: {file_md5(path)}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    state = normalize_state_dict(extract_state_dict(ckpt))
    embed_dim, ff_dim, num_layers = infer_transformer_config(state, aa_index_dim)

    num_heads = TRANSFORMER_NUM_HEADS
    tuned = ckpt.get("params") if isinstance(ckpt, dict) else None
    if tuned and "num_heads" in tuned:
        num_heads = int(tuned["num_heads"])
        print(f"  checkpoint 内含调参记录: {tuned}")
        for k, v in (("num_layers", num_layers), ("ff_dim", ff_dim)):
            if k in tuned and int(tuned[k]) != v:
                print(f"  注意: 调参记录 {k}={tuned[k]} 与权重形状推断的 {v} 不一致，"
                      f"以权重为准")
    else:
        print("  checkpoint 无调参记录，num_heads 使用配置区默认值 "
              f"{num_heads}，请与训练脚本核对")

    d_total = embed_dim + BLOSUM_DIM + aa_index_dim
    if d_total % num_heads != 0:
        raise ValueError(f"总特征维度 {d_total} 不能被 num_heads={num_heads} 整除，"
                         f"请修改配置区的 TRANSFORMER_NUM_HEADS")
    print(f"  从 checkpoint 推断 Transformer: layers={num_layers}, ff_dim={ff_dim}, "
          f"embed={embed_dim}, num_heads={num_heads}")
    model = HybridTransformer(aa_index_dim=aa_index_dim, embed_dim=embed_dim,
                              num_heads=num_heads, ff_dim=ff_dim,
                              num_layers=num_layers).to(DEVICE)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        diagnose_state(state, ckpt)
        raise
    print("  Transformer 权重加载成功 (strict=True)")
    model.eval()
    return model


@torch.no_grad()
def predict_scores(model, seqs, aa_index_features, aa_index_dim, batch_size=256):
    probs = []
    for i in range(0, len(seqs), batch_size):
        batch = [encode_sequence(s, aa_index_features, aa_index_dim)
                 for s in seqs[i:i + batch_size]]
        inputs = {k: torch.stack([b[k] for b in batch]).to(DEVICE) for k in batch[0]}
        logits = model(inputs)
        probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.array(probs)


def self_check(y, s, name, final_json=None):
    """打分后自算 AUC 与 0.5 阈值混淆矩阵，与 final_model_results.json 对照"""
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, s)
    pred = (s >= 0.5).astype(int)
    TP = int(((pred == 1) & (y == 1)).sum()); FP = int(((pred == 1) & (y == 0)).sum())
    TN = int(((pred == 0) & (y == 0)).sum()); FN = int(((pred == 0) & (y == 1)).sum())
    print(f"[自检] {name}: test ROC-AUC = {auc:.4f} | 0.5阈值混淆 TP={TP} FP={FP} "
          f"TN={TN} FN={FN}")
    if final_json:
        try:
            ref = final_json.get("test_metrics", {})
            if ref and name == "CNN":
                print(f"[对照] final_model_results.json: roc_auc={ref['roc_auc']:.4f}, "
                      f"confusion_matrix={ref['confusion_matrix']}")
                if abs(auc - ref["roc_auc"]) < 5e-4:
                    print("[对照] AUC 与 json 一致 ✔  说明权重文件与训练记录匹配")
                else:
                    print("[对照] ⚠ AUC 与 json 不一致！请确认 CKPT_CNN 是否为 "
                          "results_final 里的最终权重")
        except Exception as e:
            print(f"[对照] 读取 json 失败（不影响主流程）: {e}")


def plot_score_distribution(score1, score2):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=300, sharey=True)
    for ax, s, name in zip(axes, (score1, score2), ("Model A (CNN)", "Model B (Transformer)")):
        ax.hist(s, bins=30, range=(0, 1), color="#4C72B0", edgecolor="white", linewidth=0.4)
        ax.axvline(0.5, color="#55A868", linestyle="--", linewidth=1.2, label="0.5")
        ax.axvline(0.999, color="#C44E52", linestyle="--", linewidth=1.2, label="0.999")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Predicted probability", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Number of sequences", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Score distribution on test set", fontsize=12)
    fig.tight_layout()
    fig.savefig(Path(OUT_CSV).parent / "score_distributions.png", bbox_inches="tight")
    fig.savefig(Path(OUT_CSV).parent / "score_distributions.pdf", bbox_inches="tight")
    fig.savefig(Path(OUT_CSV).parent / "score_distributions.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    global TEST_FILE, OUT_CSV, CKPT_CNN, CKPT_TRANSFORMER, AAINDEX_XLSX, FINAL_JSON
    parser = argparse.ArgumentParser(description="Score a labeled test split with CNN and Transformer checkpoints.")
    parser.add_argument("--test-data", type=Path, default=TEST_FILE)
    parser.add_argument("--cnn-weights", type=Path, default=CKPT_CNN)
    parser.add_argument("--transformer-weights", type=Path, default=CKPT_TRANSFORMER)
    parser.add_argument("--aa-index", type=Path, default=AAINDEX_XLSX)
    parser.add_argument("--cnn-metrics", type=Path, default=FINAL_JSON)
    parser.add_argument("--output", type=Path, default=OUT_CSV)
    args = parser.parse_args()
    TEST_FILE, CKPT_CNN, CKPT_TRANSFORMER = args.test_data, args.cnn_weights, args.transformer_weights
    AAINDEX_XLSX, FINAL_JSON, OUT_CSV = args.aa_index, str(args.cnn_metrics), args.output
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    seqs, labels = [], []
    with open(TEST_FILE) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                seqs.append(parts[0].strip())
                labels.append(int(parts[1]))
    y = np.array(labels)
    print(f"读取 {len(seqs)} 条测试序列 (阳性 {y.sum()} / 阴性 {(y == 0).sum()})")

    aa_index_features, aa_index_dim = load_aa_index_features(AAINDEX_XLSX)

    print("加载 CNN ...")
    m1 = load_cnn(CKPT_CNN, aa_index_dim)
    print("加载 Transformer ...")
    m2 = load_transformer(CKPT_TRANSFORMER, aa_index_dim)

    s1 = predict_scores(m1, seqs, aa_index_features, aa_index_dim)
    s2 = predict_scores(m2, seqs, aa_index_features, aa_index_dim)

    df = pd.DataFrame({"sequence": seqs, "label": labels, "score1": s1, "score2": s2})
    df.to_csv(OUT_CSV, index=False)
    print(f"\n已保存 {OUT_CSV} —— 直接作为 consensus_validate.py / "
          f"threshold_tradeoff.py 的输入")

    final_json = None
    try:
        import json as _json
        final_json = _json.load(open(FINAL_JSON))
    except Exception:
        pass
    self_check(y, s1, "CNN", final_json)
    self_check(y, s2, "Transformer")

    for name, s in (("CNN", s1), ("Transformer", s2)):
        print(f"{name}: min={s.min():.4f}  mean={s.mean():.4f}  max={s.max():.4f}  "
              f">0.5: {(s > 0.5).sum()}  >0.999: {(s > 0.999).sum()}")
    plot_score_distribution(s1, s2)
    print("分数分布图已保存: score_distributions.png/.pdf/.svg")


if __name__ == "__main__":
    main()