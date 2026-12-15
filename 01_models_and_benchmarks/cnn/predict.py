import torch
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
import os
import argparse
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader

# 定义与训练脚本相同的BLOSUM62矩阵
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

# 加载AAIndex特征（与训练脚本相同）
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

# 预测数据集类（无标签）
class PredictionDataset(Dataset):
    def __init__(self, file_path, aa_index_features, blosum_dim, aa_index_dim):
        self.sequences = []
        
        with open(file_path, 'r') as f:
            for line in f:
                seq = line.strip()
                if seq:  # 确保序列非空
                    self.sequences.append(seq)
        
        self.aa_index_features = aa_index_features
        self.blosum_dim = blosum_dim
        self.aa_index_dim = aa_index_dim
        print(f"Loaded {len(self.sequences)} sequences for prediction")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        indices = []
        blosum_matrix = np.zeros((50, self.blosum_dim))
        aaindex_matrix = np.zeros((50, self.aa_index_dim))
        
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
            
            if aa in self.aa_index_features:
                aaindex_matrix[i] = self.aa_index_features[aa]
            else:
                aaindex_matrix[i] = self.aa_index_features['X']
        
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
            'sequence': seq  # 保留原始序列
        }

# CNN模型（与训练脚本相同）
class HybridCNN(torch.nn.Module):
    def __init__(self, vocab_size, blosum_dim, aa_index_dim, 
                 embed_dim, dropout_rate, num_filters1, num_filters2, num_filters3):
        super(HybridCNN, self).__init__()
        
        self.embedding = torch.nn.Embedding(vocab_size, embed_dim)
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim
        
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv1d(total_feature_dim, num_filters1, kernel_size=3, padding=1),
            torch.nn.BatchNorm1d(num_filters1),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.MaxPool1d(2)
        )
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv1d(num_filters1, num_filters2, kernel_size=3, padding=1),
            torch.nn.BatchNorm1d(num_filters2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.MaxPool1d(2)
        )
        self.conv3 = torch.nn.Sequential(
            torch.nn.Conv1d(num_filters2, num_filters3, kernel_size=3, padding=1),
            torch.nn.BatchNorm1d(num_filters3),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.AdaptiveMaxPool1d(1)
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(num_filters3, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(128, 2)
        )
    
    def forward(self, inputs):
        indices = inputs['indices']
        blosum = inputs['blosum']
        aaindex = inputs['aaindex']
        
        embed_out = self.embedding(indices)
        combined = torch.cat([embed_out, blosum, aaindex], dim=2)
        combined = combined.permute(0, 2, 1)
        
        x = self.conv1(combined)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='CNN Model Prediction')
    parser.add_argument('--model_weights', type=str, required=True, 
                        help='Path to trained model weights (.pth file)')
    parser.add_argument('--params_json', type=str, required=True,
                        help='Path to model parameters JSON file (final_model_results.json)')
    parser.add_argument('--aa_index_path', type=str, default=(MODEL_DIR / 'features/aaindex6.xlsx'),
                        help='Path to AAIndex features file')
    parser.add_argument('--input_file', type=str, required=True,
                        help='Path to input sequences file (txt format)')
    parser.add_argument('--output_dir', type=str, default=str(MODEL_DIR.parent / 'runs/cnn_prediction'),
                        help='Output directory for prediction results')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, 'predictions.csv')
    
    # 检查GPU可用性
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载模型参数
    import json
    with open(args.params_json, 'r') as f:
        model_data = json.load(f)
    
    best_params = model_data['best_params']
    print("Loaded model parameters:")
    for key, value in best_params.items():
        print(f"{key}: {value}")
    
    # 加载特征数据
    aa_index_features, aa_index_dim = load_aa_index_features(args.aa_index_path)
    blosum_dim = len(BLOSUM62['A'])
    
    # 初始化模型
    model = HybridCNN(
        vocab_size=vocab_size,
        blosum_dim=blosum_dim,
        aa_index_dim=aa_index_dim,
        embed_dim=best_params['embed_dim'],
        dropout_rate=best_params['dropout_rate'],
        num_filters1=best_params['num_filters1'],
        num_filters2=best_params['num_filters2'],
        num_filters3=best_params['num_filters3']
    ).to(device)
    
    # 加载模型权重
    model.load_state_dict(torch.load(args.model_weights, map_location=device))
    model.eval()
    print(f"Model loaded from {args.model_weights}")
    
    # 创建预测数据集
    dataset = PredictionDataset(
        args.input_file,
        aa_index_features,
        blosum_dim,
        aa_index_dim
    )
    
    # 创建数据加载器
    dataloader = DataLoader(
        dataset, 
        batch_size=64,  # 可根据GPU内存调整
        shuffle=False
    )
    
    # 进行预测
    all_sequences = []
    all_probs = []
    all_preds = []
    
    with torch.no_grad():
        for batch in dataloader:
            sequences = batch.pop('sequence')
            inputs = {k: v.to(device) for k, v in batch.items()}
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # 正类概率
            preds = torch.argmax(outputs, dim=1)  # 预测类别 (0或1)
            
            all_sequences.extend(sequences)
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    
    # 保存结果到CSV
    results_df = pd.DataFrame({
        'Sequence': all_sequences,
        'Probability': all_probs,
        'Prediction': all_preds
    })
    
    # 添加解释性标签
    results_df['Class'] = results_df['Prediction'].map({0: 'Negative', 1: 'Positive'})
    
    # 排序：高概率在前
#    results_df = results_df.sort_values(by='Probability', ascending=False)
    
    results_df.to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")
    print(f"Total sequences predicted: {len(results_df)}")
    print(f"Positive predictions: {results_df['Prediction'].sum()} ({results_df['Prediction'].mean()*100:.2f}%)")

if __name__ == '__main__':
    main()