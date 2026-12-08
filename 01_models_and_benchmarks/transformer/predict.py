import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import math
import os
import argparse
import json
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# BLOSUM62矩阵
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
    'X': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # 未知氨基酸
}

# 氨基酸列表
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWYX'
aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
vocab_size = len(AMINO_ACIDS)

# 加载AAIndex特征
def load_aa_index_features(file_path=(MODEL_DIR / 'features/aaindex6.xlsx')):
    try:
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
    except Exception as e:
        print(f"Warning: Could not load AAIndex features: {e}")
        print("Using default AAIndex features (all zeros)")
        # 创建一个默认的特征字典，所有特征为零
        feature_dict = {aa: [0.0] * 10 for aa in AMINO_ACIDS}
        feature_dict['X'] = [0.0] * 10
        return feature_dict, 10

# 位置编码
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

# 注意力池化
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

# 混合特征Transformer模型
class HybridTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, blosum_dim, aa_index_dim, 
                 num_heads, ff_dim, num_layers, dropout=0.2):
        super(HybridTransformer, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim
        
        # 确保维度兼容
        if total_feature_dim % num_heads != 0:
            # 找到最接近的兼容维度
            new_dim = total_feature_dim
            while new_dim % num_heads != 0:
                new_dim += 1
            print(f"Warning: d_model ({total_feature_dim}) not divisible by num_heads ({num_heads})")
            print(f"Adjusting d_model to {new_dim} for compatibility")
            total_feature_dim = new_dim
        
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
        
        # 如果需要调整维度
        if combined.size(2) != self.feature_fusion[0].in_features:
            # 使用线性层调整维度
            combined = nn.Linear(combined.size(2), self.feature_fusion[0].in_features).to(combined.device)(combined)
        
        fused = self.feature_fusion(combined)
        
        fused = self.pos_encoder(fused)
        
        transformer_out = self.transformer(fused)
        
        pooled = self.pool(transformer_out)
        
        return self.classifier(pooled)

# 序列预处理函数
def preprocess_sequence(seq, aa_index_features, blosum_dim, aa_index_dim):
    """将单个序列转换为模型输入张量"""
    indices = []
    blosum_matrix = np.zeros((50, blosum_dim))
    aaindex_matrix = np.zeros((50, aa_index_dim))
    
    for i, aa in enumerate(seq[:50]):
        if aa in aa_to_idx:
            idx_val = aa_to_idx[aa]
        else:
            idx_val = aa_to_idx['X']
        indices.append(idx_val)
        
        if aa in BLOSUM62:
            blosum_matrix[i] = BLOSUM62[aa]
        else:
            blosum_matrix[i] = BLOSUM62['X']
        
        if aa in aa_index_features:
            aaindex_matrix[i] = aa_index_features[aa]
        else:
            aaindex_matrix[i] = aa_index_features['X']
    
    if len(seq) < 50:
        for i in range(len(seq), 50):
            indices.append(aa_to_idx['X'])
            blosum_matrix[i] = BLOSUM62['X']
            aaindex_matrix[i] = aa_index_features['X']
    else:
        indices = indices[:50]
    
    return {
        'indices': torch.tensor(indices, dtype=torch.long).unsqueeze(0),  # 添加批次维度
        'blosum': torch.tensor(blosum_matrix, dtype=torch.float32).unsqueeze(0),
        'aaindex': torch.tensor(aaindex_matrix, dtype=torch.float32).unsqueeze(0)
    }

# 加载模型和超参数
def load_model_and_params(model_path, vocab_size, blosum_dim, aa_index_dim, device):
    """加载预训练模型和超参数"""
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device)
    
    # 从检查点获取超参数
    if 'params' in checkpoint:
        params = checkpoint['params']
        print("Loaded hyperparameters from checkpoint:")
        for k, v in params.items():
            print(f"  {k}: {v}")
    else:
        # 使用默认超参数
        print("Warning: No hyperparameters found in checkpoint. Using defaults.")
        params = {
            'num_heads': 6,
            'ff_dim': 256,
            'num_layers': 3,
            'dropout': 0.2
        }
    
    # 创建模型实例（使用保存的超参数）
    model = HybridTransformer(
        vocab_size=vocab_size,
        embed_dim=16,  # 必须与训练时一致
        blosum_dim=blosum_dim,
        aa_index_dim=aa_index_dim,
        num_heads=params.get('num_heads', 6),
        ff_dim=params.get('ff_dim', 256),
        num_layers=params.get('num_layers', 3),
        dropout=params.get('dropout', 0.2)
    ).to(device)
    
    # 加载模型状态
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        # 尝试直接加载整个模型
        model = checkpoint
    
    model.eval()  # 设置为评估模式
    print(f"Model loaded from {model_path}")
    return model

# 主预测函数
def predict_sequences(model, sequences, aa_index_features, blosum_dim, aa_index_dim, device):
    """预测序列列表"""
    results = []
    
    for i, seq in enumerate(sequences):
        if (i + 1) % 100 == 0:
            print(f"Processing sequence {i+1}/{len(sequences)}...")
        
        # 预处理序列
        inputs = preprocess_sequence(seq, aa_index_features, blosum_dim, aa_index_dim)
        
        # 移动到设备
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 预测
        with torch.no_grad():
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[0]  # 获取第一个（也是唯一一个）批次的概率
            
        # 获取正类概率（索引1）
        positive_prob = probs[1].item()
        prediction = 1 if positive_prob > 0.5 else 0
        
        results.append({
            'sequence': seq,
            'prediction': prediction,
            'probability_positive': positive_prob,
            'probability_negative': probs[0].item()
        })
    
    return results

# 保存预测结果
def save_predictions(results, output_dir, filename='predictions.csv'):
    """保存预测结果到CSV文件"""
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)
    
    # 转换为DataFrame并保存
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
    return output_path

# 主函数
def main(args):
    # 1. 加载特征
    print("Loading AAIndex features...")
    aa_index_features, aa_index_dim = load_aa_index_features(args.feature_path)
    blosum_dim = len(BLOSUM62['A'])
    
    # 2. 加载模型和超参数
    print("Loading model...")
    model = load_model_and_params(args.model_path, vocab_size, blosum_dim, aa_index_dim, device)
    
    # 3. 读取输入序列
    print(f"Reading sequences from {args.input_file}...")
    with open(args.input_file, 'r') as f:
        sequences = [line.strip() for line in f if line.strip()]
    
    print(f"Found {len(sequences)} sequences for prediction")
    
    # 4. 执行预测
    print("Predicting...")
    results = predict_sequences(model, sequences, aa_index_features, blosum_dim, aa_index_dim, device)
    
    # 5. 保存结果
    output_filename = f"transformer_predictions_{Path(args.input_file).stem}.csv"
    save_predictions(results, args.output_dir, output_filename)
    
    # 打印前5个结果作为示例
    print("\nSample predictions:")
    for i, res in enumerate(results[:5]):
        print(f"{i+1}. {res['sequence'][:20]}... | Prediction: {res['prediction']} | Prob: {res['probability_positive']:.4f}")

if __name__ == '__main__':
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='Hybrid Transformer Sequence Predictor')
    parser.add_argument('--model_path', type=str, default=str(MODEL_DIR / 'transformer/best_hybrid_transformer_model.pth'),
                        help='Path to trained model file (default: manuscript checkpoint beside this script)')
    parser.add_argument('--input_file', type=str, required=True,
                        help='Path to input file containing sequences (one per line)')
    parser.add_argument('--output_dir', type=str, default=str(MODEL_DIR.parent / 'runs/transformer_prediction'),
                        help='Output directory for predictions (default: runs/transformer_prediction)')
    parser.add_argument('--feature_path', type=str, default=(MODEL_DIR / 'features/aaindex6.xlsx'),
                        help='Path to AAIndex feature file (default: 01_models_and_benchmarks/features/aaindex6.xlsx)')
    
    args = parser.parse_args()
    
    print("\n=== Hybrid Transformer Prediction ===")
    print(f"Model: {args.model_path}")
    print(f"Input file: {args.input_file}")
    print(f"Output directory: {args.output_dir}")
    print(f"Feature file: {args.feature_path}")
    
    main(args)