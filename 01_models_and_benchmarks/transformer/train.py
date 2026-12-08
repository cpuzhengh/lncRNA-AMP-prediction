import torch
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import math
import os
import time
import json
import matplotlib.pyplot as plt
import random
import itertools
import argparse
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
from sklearn.model_selection import ParameterGrid

# 设置随机种子以确保可重复性
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# BLOSUM62矩阵（保持不变）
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

# 混合特征数据集类（保持不变）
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
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# 位置编码（保持不变）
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

# 注意力池化（保持不变）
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

# 混合特征Transformer模型（修改维度处理）
class HybridTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, blosum_dim, aa_index_dim, 
                 num_heads=None, ff_dim=None, num_layers=3, dropout=0.2):
        super(HybridTransformer, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim
        
        # 智能选择注意力头数
        if num_heads is None:
            # 找出所有可能的因子
            factors = []
            for i in range(1, total_feature_dim + 1):
                if total_feature_dim % i == 0:
                    factors.append(i)
            
            # 优先选择4或8头（常见配置）
            if 8 in factors:
                num_heads = 8
            elif 4 in factors:
                num_heads = 4
            elif factors:  # 选择最大的因子
                num_heads = factors[-1]
            else:  # 没有因子，使用1
                num_heads = 1
            print(f"Auto-selected num_heads: {num_heads} for d_model={total_feature_dim}")
        
        # 确保维度兼容
        if total_feature_dim % num_heads != 0:
            # 找到最接近的兼容维度
            new_dim = total_feature_dim
            while new_dim % num_heads != 0:
                new_dim += 1
            print(f"Warning: d_model ({total_feature_dim}) not divisible by num_heads ({num_heads})")
            print(f"Adjusting d_model to {new_dim} for compatibility")
            total_feature_dim = new_dim
        
        # 智能选择FFN维度
        if ff_dim is None:
            # FFN维度通常是d_model的2-4倍
            ff_dim = total_feature_dim * 4
            print(f"Auto-selected ff_dim: {ff_dim}")
        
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

# 训练函数（添加早停机制）（保持不变）
def train_epoch(model, dataloader, criterion, optimizer, device):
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
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    return total_loss / len(dataloader), correct / total

# 评估函数（保持不变）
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
        'loss': total_loss / len(dataloader),
        'accuracy': accuracy_score(all_labels, all_preds),
        'roc_auc': roc_auc_score(all_labels, all_probs),
        'pr_auc': average_precision_score(all_labels, all_probs),
        'f1': f1_score(all_labels, all_preds),
        'mcc': matthews_corrcoef(all_labels, all_preds)
    }
    
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    metrics['confusion_matrix'] = [[tn, fp], [fn, tp]]
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    return metrics, all_labels, all_probs, all_preds

# 早停机制类（保持不变）
class EarlyStopping:
    def __init__(self, patience=5, delta=0, verbose=True):
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf

    def __call__(self, val_loss):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

# 绘制训练曲线（保持不变）
def plot_training_history(train_losses, val_losses, train_accs, val_accs, filename='training_history.png'):
    plt.figure(figsize=(12, 10))
    
    plt.subplot(2, 1, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(2, 1, 2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(val_accs, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# 绘制性能指标比较图（保持不变）
def plot_metrics_comparison(results, filename='hyperparam_comparison.png'):
    param_names = list(results[0]['params'].keys())
    metrics = ['val_roc_auc', 'val_accuracy', 'val_f1']
    
    plt.figure(figsize=(15, 10))
    
    for i, metric in enumerate(metrics):
        plt.subplot(2, 2, i+1)
        
        # 为每个超参数组合绘制性能指标
        for param in param_names:
            param_values = [str(r['params'][param]) for r in results]
            metric_values = [r['metrics'][metric] for r in results]
            
            plt.plot(param_values, metric_values, 'o-', label=param)
        
        plt.title(f'{metric.upper()} Comparison')
        plt.xlabel('Hyperparameter Values')
        plt.ylabel(metric.upper())
        plt.xticks(rotation=45)
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# 保存检查点（保持不变）
def save_checkpoint(state, filename="checkpoint.pth.tar"):
    torch.save(state, filename)
    print(f"Checkpoint saved to {filename}")

# 加载检查点（保持不变）
def load_checkpoint(filename, model, optimizer=None):
    if os.path.isfile(filename):
        print(f"Loading checkpoint '{filename}'")
        checkpoint = torch.load(filename)
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Loaded checkpoint (trial: {checkpoint.get('trial_idx', 'N/A')}, "
              f"epoch: {checkpoint.get('epoch', 'N/A')})")
        return checkpoint
    else:
        print(f"No checkpoint found at '{filename}'")
        return None

# 超参数优化主函数（修复变量定义问题）
def hyperparameter_tuning(args):
    set_seed(42)
    print("Starting Hyperparameter Tuning for Hybrid Transformer...")
    start_time = time.time()
    
    # 1. 加载特征数据
    print("Loading feature data...")
    try:
        aa_index_features, aa_index_dim = load_aa_index_features(args.aa_index_path)
    except Exception as e:
        print(f"Error loading AAIndex features: {e}")
        print("Using default AAIndex features (dimension=0)")
        aa_index_features = {}
        aa_index_dim = 0
    
    blosum_dim = len(BLOSUM62['A'])
    embed_dim = 16  # 明确设置嵌入维度
    
    # 计算总特征维度
    total_feature_dim = embed_dim + blosum_dim + aa_index_dim
    print(f"Total feature dimension: {total_feature_dim}")
    
    # 找出所有可能的因数作为注意力头选项
    possible_heads = []
    for i in range(1, total_feature_dim + 1):
        if total_feature_dim % i == 0:
            possible_heads.append(i)
    
    # 限制最大头数不超过16（可选）
    possible_heads = [h for h in possible_heads if h <= 16]
    
    if not possible_heads:
        print("Warning: No valid attention heads found. Using default value 1.")
        possible_heads = [1]
    
    print(f"Possible num_heads values: {possible_heads}")
    
    # 2. 创建数据集
    print("Creating datasets...")
    try:
        train_dataset = HybridFeatureDataset(args.train_data, aa_index_features, blosum_dim, aa_index_dim)
        valid_dataset = HybridFeatureDataset(args.valid_data, aa_index_features, blosum_dim, aa_index_dim)
        test_dataset = HybridFeatureDataset(args.test_data, aa_index_features, blosum_dim, aa_index_dim)
    except Exception as e:
        print(f"Error loading datasets: {e}")
        print("Exiting...")
        return
    
    # 3. 创建数据加载器
    batch_size = 64
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        collate_fn=lambda x: {
            'indices': torch.stack([item['indices'] for item in x]),
            'blosum': torch.stack([item['blosum'] for item in x]),
            'aaindex': torch.stack([item['aaindex'] for item in x]),
            'label': torch.tensor([item['label'] for item in x])
        }
    )
    
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=lambda x: {
            'indices': torch.stack([item['indices'] for item in x]),
            'blosum': torch.stack([item['blosum'] for item in x]),
            'aaindex': torch.stack([item['aaindex'] for item in x]),
            'label': torch.tensor([item['label'] for item in x])
        }
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=lambda x: {
            'indices': torch.stack([item['indices'] for item in x]),
            'blosum': torch.stack([item['blosum'] for item in x]),
            'aaindex': torch.stack([item['aaindex'] for item in x]),
            'label': torch.tensor([item['label'] for item in x])
        }
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(valid_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # 4. 定义超参数网格
    param_grid = {
        'learning_rate': [0.001, 0.0005, 0.0001],
        'num_layers': [2, 3, 4],
        'num_heads': possible_heads,  # 只使用有效的头数
        'ff_dim': [128, 256, 512],
        'dropout': [0.1, 0.2, 0.3],
        'weight_decay': [1e-4, 1e-5, 0]
    }
    
    # 转换为ParameterGrid
    param_combinations_all = list(ParameterGrid(param_grid))
    total_combinations = len(param_combinations_all)
    
    # 随机选择指定数量的超参数组合
    if args.num_trials is not None and args.num_trials < total_combinations:
        print(f"Randomly selecting {args.num_trials} hyperparameter combinations out of {total_combinations}")
        param_combinations = random.sample(param_combinations_all, args.num_trials)
    else:
        param_combinations = param_combinations_all
        args.num_trials = total_combinations
    
    print(f"Number of trials to run: {len(param_combinations)}")
    
    # 5. 存储所有结果
    all_results = []
    best_val_auc = -np.inf  # 使用负无穷初始化
    best_params = None
    best_model = None
    skipped_count = 0  # 添加计数器
    
    # 6. 超参数搜索
    for idx, params in enumerate(param_combinations):
        print(f"\n=== Running trial {idx+1}/{len(param_combinations)} ===")
        print(f"Parameters: {params}")
        
        # 初始化模型（不再需要维度检查）
        model = HybridTransformer(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            blosum_dim=blosum_dim,
            aa_index_dim=aa_index_dim,
            num_heads=params['num_heads'],
            ff_dim=params['ff_dim'],
            num_layers=params['num_layers'],
            dropout=params['dropout']
        ).to(device)
        
        # 设置训练参数
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), 
                               lr=params['learning_rate'], 
                               weight_decay=params['weight_decay'])
        
        # 训练模型（带早停）
        epochs = args.epochs
        early_stopping = EarlyStopping(patience=10, verbose=True)
        train_losses, val_losses = [], []
        train_accs, val_accs = [], []
        best_epoch = 0
        best_val_auc_trial = 0.0  # 每个trial内部的最佳val_auc
        best_model_state = None
        
        # 检查点恢复
        if args.resume:
            checkpoint = load_checkpoint(args.checkpoint, model, optimizer)
            if checkpoint:
                train_losses = checkpoint.get('train_losses', [])
                val_losses = checkpoint.get('val_losses', [])
                train_accs = checkpoint.get('train_accs', [])
                val_accs = checkpoint.get('val_accs', [])
                best_epoch = checkpoint.get('best_epoch', 0)
                best_val_auc_trial = checkpoint.get('best_val_auc', 0.0)
                best_model_state = checkpoint.get('best_model_state', None)
                early_stopping.counter = checkpoint.get('early_stopping_counter', 0)
                early_stopping.best_score = checkpoint.get('early_stopping_best_score', None)
                start_epoch = checkpoint.get('epoch', 0)
                print(f"Resuming training from epoch {start_epoch}")
            else:
                start_epoch = 0
        else:
            start_epoch = 0
        
        for epoch in range(start_epoch, epochs):
            epoch_start = time.time()
            
            # 训练
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            
            # 验证
            val_metrics, _, _, _ = evaluate(model, valid_loader, criterion, device)
            val_loss = val_metrics['loss']
            val_auc = val_metrics['roc_auc']
            val_losses.append(val_loss)
            val_accs.append(val_metrics['accuracy'])
            
            epoch_time = time.time() - epoch_start
            print(f"Epoch [{epoch+1}/{epochs}] ({epoch_time:.1f}s) | "
                  f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']:.4f} | "
                  f"Val AUC: {val_auc:.4f}")
            
            # 检查是否最佳模型
            if val_auc > best_val_auc_trial:
                best_val_auc_trial = val_auc
                best_epoch = epoch
                best_model_state = model.state_dict().copy()
                print(f"New best model for trial at epoch {epoch+1} with Val AUC: {best_val_auc_trial:.4f}")
            
            # 早停检查
            early_stopping(val_loss)
            if early_stopping.early_stop:
                print(f"Early stopping at epoch {epoch+1}")
                break
            
            # 保存检查点
            if args.checkpoint_freq and (epoch + 1) % args.checkpoint_freq == 0:
                checkpoint = {
                    'trial_idx': idx,
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_losses': train_losses,
                    'val_losses': val_losses,
                    'train_accs': train_accs,
                    'val_accs': val_accs,
                    'early_stopping_counter': early_stopping.counter,
                    'early_stopping_best_score': early_stopping.best_score,
                    'params': params,
                    'best_epoch': best_epoch,
                    'best_val_auc': best_val_auc_trial,
                    'best_model_state': best_model_state
                }
                save_checkpoint(checkpoint, args.checkpoint)
        
        # 保存训练历史图
        plot_filename = args.output_dir / f"training_history_trial_{idx+1}.png"
        plot_training_history(train_losses, val_losses, train_accs, val_accs, plot_filename)
        
        # 评估最佳模型
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        val_metrics, _, _, _ = evaluate(model, valid_loader, criterion, device)
        
        # 存储结果
        trial_result = {
            'trial_id': idx+1,
            'params': params,
            'metrics': {
                'val_roc_auc': val_metrics['roc_auc'],
                'val_accuracy': val_metrics['accuracy'],
                'val_f1': val_metrics['f1'],
                'val_loss': val_metrics['loss'],
                'best_epoch': best_epoch
            },
            'training_history': {
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_accs': train_accs,
                'val_accs': val_accs
            }
        }
        
        all_results.append(trial_result)
        print(f"Trial {idx+1} completed. Val AUC: {val_metrics['roc_auc']:.4f}")
        
        # 检查是否全局最佳
        if val_metrics['roc_auc'] > best_val_auc:
            best_val_auc = val_metrics['roc_auc']
            best_params = params
            best_model = model
            print(f"New best model found with Val AUC: {best_val_auc:.4f}")
    
    # 7. 评估最佳模型前添加检查
    if best_model is None:
        print("\n⚠️ Warning: No valid model was trained!")
        print(f"  Total trials attempted: {len(param_combinations)}")
        print(f"  Possible reasons:")
        print(f"  1. All trials skipped due to dimension mismatch")
        print(f"  2. AAIndex feature file not found: (MODEL_DIR / 'features/aaindex6.xlsx')")
        print(f"  3. Check the --train_data, --valid_data and --test_data paths.")
        print(f"  4. Total feature dimension: {total_feature_dim}")
        print(f"  5. Valid attention heads: {possible_heads}")
        return
    
    print("\nEvaluating best model on test set...")
    test_metrics, _, _, _ = evaluate(best_model, test_loader, criterion, device)
    
    # 8. 保存所有结果
    print("\nSaving results...")
    
    # 保存超参数搜索结果
    with open(args.output_dir / 'hyperparam_search_results.json', 'w') as f:
        json.dump(all_results, f, indent=4)
    
    # 保存最佳模型
    torch.save({
        'params': best_params,
        'model_state_dict': best_model.state_dict(),
        'test_metrics': test_metrics
    }, args.output_dir / 'best_hybrid_transformer_model.pth')
    
    # 绘制超参数比较图
    plot_metrics_comparison(all_results, args.output_dir / 'hyperparam_comparison.png')
    
    # 9. 输出总结报告
    print("\n=== HYPERPARAMETER TUNING SUMMARY ===")
    print(f"Total trials: {len(all_results)}")
    print(f"Best validation AUC: {best_val_auc:.4f}")
    print(f"Best parameters: {best_params}")
    
    print("\nTest Set Results with Best Model:")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"ROC AUC: {test_metrics['roc_auc']:.4f}")
    print(f"PR AUC: {test_metrics['pr_auc']:.4f}")
    print(f"F1 Score: {test_metrics['f1']:.4f}")
    
    # 保存文本报告
    with open(args.output_dir / 'hyperparam_tuning_report.txt', 'w') as f:
        f.write("Hybrid Transformer Hyperparameter Tuning Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total trials conducted: {len(all_results)}\n")
        f.write(f"Best validation AUC: {best_val_auc:.4f}\n")
        f.write(f"Best parameters:\n")
        for k, v in best_params.items():
            f.write(f"  {k}: {v}\n")
        
        f.write("\nTest Set Results with Best Model:\n")
        for key, value in test_metrics.items():
            if key != 'confusion_matrix':
                f.write(f"{key}: {value:.4f}\n")
        
        f.write("\nTop 5 Configurations:\n")
        # 按验证AUC排序
        sorted_results = sorted(all_results, key=lambda x: x['metrics']['val_roc_auc'], reverse=True)[:5]
        for i, res in enumerate(sorted_results):
            f.write(f"\n#{i+1}: Val AUC = {res['metrics']['val_roc_auc']:.4f}\n")
            f.write(f"Parameters: {res['params']}\n")
    
    total_time = time.time() - start_time
    print(f"\nHyperparameter tuning completed in {total_time/3600:.2f} hours")
    print("Results saved to hyperparam_search_results.json and hyperparam_tuning_report.txt")

if __name__ == '__main__':
    # 添加命令行参数解析
    parser = argparse.ArgumentParser(description='Hybrid Transformer Hyperparameter Tuning')
    parser.add_argument('--num_trials', type=int, default=None,
                        help='Number of hyperparameter combinations to try (default: all)')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of epochs per trial (default: 200)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from checkpoint')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint file')
    parser.add_argument('--checkpoint_freq', type=int, default=50,
                        help='Frequency (in epochs) to save checkpoints')
    
    parser.add_argument('--train_data', type=Path, default=MODEL_DIR / 'sequence_splits/train.txt')
    parser.add_argument('--valid_data', type=Path, default=MODEL_DIR / 'sequence_splits/validation.txt')
    parser.add_argument('--test_data', type=Path, default=MODEL_DIR / 'sequence_splits/test.txt')
    parser.add_argument('--aa_index_path', type=Path, default=MODEL_DIR / 'features/aaindex6.xlsx')
    parser.add_argument('--output-dir', type=Path, default=MODEL_DIR.parent / 'runs/transformer_training')
    args = parser.parse_args()
    for input_path in (args.train_data, args.valid_data, args.test_data, args.aa_index_path):
        if not input_path.is_file():
            parser.error(f'Input file not found: {input_path}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        args.checkpoint = args.output_dir / 'checkpoint.pth.tar'
    
    # 打印参数设置
    print("\n=== Command Line Arguments ===")
    print(f"Number of trials: {args.num_trials if args.num_trials is not None else 'All combinations'}")
    print(f"Epochs per trial: {args.epochs}")
    print(f"Resume training: {args.resume}")
    print(f"Checkpoint file: {args.checkpoint}")
    print(f"Checkpoint frequency: every {args.checkpoint_freq} epochs")
    
    hyperparameter_tuning(args)