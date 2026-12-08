import torch
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os
import time
import json
import matplotlib.pyplot as plt
import random
import argparse
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, confusion_matrix, f1_score, matthews_corrcoef
import seaborn as sns
from collections import defaultdict
import optuna
from optuna.samplers import TPESampler
import joblib  # 用于保存检查点

# 设置随机种子以确保可重复性
def set_seed(seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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

# 混合特征数据集类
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

# CNN模型（混合特征）
class HybridCNN(nn.Module):
    def __init__(self, vocab_size, blosum_dim, aa_index_dim, 
                 embed_dim, dropout_rate, num_filters1, num_filters2, num_filters3):
        super(HybridCNN, self).__init__()
        
        # 可学习嵌入层
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # 计算总特征维度
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim
        
        # CNN架构
        self.conv1 = nn.Sequential(
            nn.Conv1d(total_feature_dim, num_filters1, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters1),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.MaxPool1d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(num_filters1, num_filters2, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.MaxPool1d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(num_filters2, num_filters3, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters3),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.AdaptiveMaxPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(num_filters3, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 2)
        )
    
    def forward(self, inputs):
        # 获取三种特征
        indices = inputs['indices']
        blosum = inputs['blosum']
        aaindex = inputs['aaindex']
        
        # 嵌入层处理
        embed_out = self.embedding(indices)  # [batch_size, seq_len, embed_dim]
        
        # 拼接特征
        combined = torch.cat([embed_out, blosum, aaindex], dim=2)  # [batch_size, seq_len, total_dim]
        
        # 调整维度用于卷积: [batch_size, channels, seq_len]
        combined = combined.permute(0, 2, 1)
        
        # 通过CNN
        x = self.conv1(combined)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)  # 展平
        return self.classifier(x)

# 训练函数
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

# 评估函数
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
    
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)  # 转换为Python整数

    metrics = {
        'loss': float(total_loss / len(dataloader)),
        'accuracy': float(accuracy_score(all_labels, all_preds)),
        'roc_auc': float(roc_auc_score(all_labels, all_probs)),
        'pr_auc': float(average_precision_score(all_labels, all_probs)),
        'f1': float(f1_score(all_labels, all_preds)),
        'mcc': float(matthews_corrcoef(all_labels, all_preds)),
        'confusion_matrix': [[tn, fp], [fn, tp]],
        'sensitivity': float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        'precision': float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    }
    
    return metrics, all_labels, all_probs, all_preds

# 定义目标函数用于贝叶斯优化（带检查点）
def objective(trial, args, train_dataset, valid_dataset, checkpoint_dir):
    # 创建检查点目录
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 建议超参数
    params = {
        'lr': trial.suggest_float('lr', 1e-5, 1e-3, log=True),
        'embed_dim': trial.suggest_categorical('embed_dim', [16, 32, 64]),
        'dropout_rate': trial.suggest_float('dropout_rate', 0.3, 0.7),
        'num_filters1': trial.suggest_categorical('num_filters1', [32, 64, 128]),
        'num_filters2': trial.suggest_categorical('num_filters2', [64, 128, 256]),
        'num_filters3': trial.suggest_categorical('num_filters3', [128, 256, 512]),
        'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128])
    }
    
    # 获取特征维度
    _, aa_index_dim = load_aa_index_features(args.aa_index_path)
    blosum_dim = len(BLOSUM62['A'])
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=params['batch_size'], shuffle=True
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=params['batch_size'], shuffle=False
    )
    
    # 初始化模型
    model = HybridCNN(
        vocab_size=vocab_size,
        blosum_dim=blosum_dim,
        aa_index_dim=aa_index_dim,
        embed_dim=params['embed_dim'],
        dropout_rate=params['dropout_rate'],
        num_filters1=params['num_filters1'],
        num_filters2=params['num_filters2'],
        num_filters3=params['num_filters3']
    ).to(device)
    
    # 设置训练参数
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=params['lr'], weight_decay=1e-4)
    
    # 检查点路径
    checkpoint_path = os.path.join(checkpoint_dir, f"trial_{trial.number}.pt")
    
    # 如果存在检查点，恢复状态
    start_epoch = 0
    best_val_auc = 0
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_auc = checkpoint['best_val_auc']
        print(f"Resuming trial {trial.number} from epoch {start_epoch}")
    
    # 训练模型（带早停）
    patience = 5
    patience_counter = 0
    max_epochs = args.epochs
    
    for epoch in range(start_epoch, max_epochs):
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 验证
        val_metrics, _, _, _ = evaluate(model, valid_loader, criterion, device)
        val_auc = val_metrics['roc_auc']
        
        # 向optuna报告中间结果
        trial.report(val_auc, epoch)
        
        # 处理剪枝（如果试验应被剪枝）
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
        
        # 早停判断
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # 保存检查点
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_auc': best_val_auc,
            'params': params
        }, checkpoint_path)
    
    # 保存训练历史和参数
    trial.set_user_attr("params", params)
    return best_val_auc

# 超参数优化主函数（带检查点恢复）
def hyperparameter_tuning(args):
    set_seed(args.seed)
    print("Starting Bayesian hyperparameter optimization for CNN...")
    start_time = time.time()
    
    # 加载特征数据
    print("Loading feature data...")
    aa_index_features, aa_index_dim = load_aa_index_features(args.aa_index_path)
    blosum_dim = len(BLOSUM62['A'])
    
    # 创建数据集
    print("Creating datasets...")
    train_dataset = HybridFeatureDataset(args.train_data, aa_index_features, blosum_dim, aa_index_dim)
    valid_dataset = HybridFeatureDataset(args.valid_data, aa_index_features, blosum_dim, aa_index_dim)
    test_dataset = HybridFeatureDataset(args.test_data, aa_index_features, blosum_dim, aa_index_dim)
    
    # 检查点目录
    checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
    study_path = os.path.join(args.output_dir, "optuna_study.pkl")
    
    # 尝试加载现有研究
    if os.path.exists(study_path):
        print("Loading existing study...")
        study = joblib.load(study_path)
    else:
        # 创建新的Optuna study
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=args.seed),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
            study_name="cnn_hyperparam_tuning"
        )
    
    # 运行优化
    study.optimize(
        lambda trial: objective(trial, args, train_dataset, valid_dataset, checkpoint_dir), 
        n_trials=args.n_trials,
        callbacks=[lambda study, trial: joblib.dump(study, study_path)],  # 每次试验后保存
        show_progress_bar=True
    )
    
    # 输出最佳参数
    best_params = study.best_params
    best_val_auc = study.best_value
    print(f"\nBest parameters: {best_params}")
    print(f"Best validation AUC: {best_val_auc:.4f}")
    
    # 保存所有试验结果
    results = defaultdict(list)
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            results['trials'].append({
                'params': trial.user_attrs.get('params', {}),
                'value': trial.value,
                'number': trial.number
            })
    
    with open(os.path.join(args.output_dir, 'hyperparameter_results.json'), 'w') as f:
        json.dump(dict(results), f, indent=4)
    
    # 可视化参数重要性
    fig = optuna.visualization.plot_param_importances(study)
    fig.write_image(os.path.join(args.output_dir, "param_importances.png"))
    
    # 训练最终模型（完整训练过程）
    final_model = train_final_model(best_params, aa_index_features, blosum_dim, aa_index_dim, args)
    
    total_time = time.time() - start_time
    print(f"\nHyperparameter tuning completed in {total_time:.1f} seconds")
    
    return best_params, final_model

def train_final_model(best_params, aa_index_features, blosum_dim, aa_index_dim, args):
    """使用最佳参数训练最终模型（完整训练过程）"""
    print("\nTraining final model with best parameters...")
    
    # 创建数据集
    train_dataset = HybridFeatureDataset(args.train_data, aa_index_features, blosum_dim, aa_index_dim)
    valid_dataset = HybridFeatureDataset(args.valid_data, aa_index_features, blosum_dim, aa_index_dim)
    test_dataset = HybridFeatureDataset(args.test_data, aa_index_features, blosum_dim, aa_index_dim)
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=best_params['batch_size'], shuffle=True
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=best_params['batch_size'], shuffle=False
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=best_params['batch_size'], shuffle=False
    )
    
    # 获取特征维度
    _, aa_index_dim = load_aa_index_features(args.aa_index_path)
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
    
    # 设置训练参数
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=best_params['lr'], weight_decay=1e-4)
    
    # 完整训练过程（无早停）
    train_history = {'loss': [], 'acc': []}
    val_history = {'loss': [], 'acc': [], 'auc': []}
    
    # 检查点设置
    checkpoint_path = os.path.join(args.output_dir, "final_model_checkpoint.pt")
    best_val_auc = 0
    start_epoch = 0
    
    # 尝试加载检查点
    if os.path.exists(checkpoint_path) and args.resume:
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_auc = checkpoint['best_val_auc']
        train_history = checkpoint['train_history']
        val_history = checkpoint['val_history']
        print(f"Resuming final training from epoch {start_epoch}")
    
    for epoch in range(start_epoch, args.final_epochs):
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 验证
        val_metrics, _, _, _ = evaluate(model, valid_loader, criterion, device)
        val_auc = val_metrics['roc_auc']
        
        # 记录历史
        train_history['loss'].append(train_loss)
        train_history['acc'].append(train_acc)
        val_history['loss'].append(val_metrics['loss'])
        val_history['acc'].append(val_metrics['accuracy'])
        val_history['auc'].append(val_auc)
        
        # 更新最佳模型
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            # 保存最佳模型权重
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model_weights.pth'))
        
        # 保存检查点
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_auc': best_val_auc,
            'train_history': train_history,
            'val_history': val_history
        }, checkpoint_path)
        
        # 打印进度
        print(f"Epoch {epoch+1}/{args.final_epochs} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, AUC: {val_auc:.4f}")
    
    # 加载最佳模型权重
    model.load_state_dict(torch.load(os.path.join(args.output_dir, 'best_model_weights.pth')))
    
    # 可视化完整训练过程
    plt.figure(figsize=(15, 10))
    
    # 损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(train_history['loss'], label='Train')
    plt.plot(val_history['loss'], label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    plt.legend()
    plt.grid(True)
    
    # 准确率曲线
    plt.subplot(2, 2, 2)
    plt.plot(train_history['acc'], label='Train')
    plt.plot(val_history['acc'], label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training & Validation Accuracy')
    plt.legend()
    plt.grid(True)
    
    # AUC曲线
    plt.subplot(2, 2, 3)
    plt.plot(val_history['auc'])
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.title('Validation ROC AUC')
    plt.grid(True)
    
    # 参数信息
    plt.subplot(2, 2, 4)
    param_text = "\n".join([f"{k}: {v}" for k, v in best_params.items()])
    plt.text(0.1, 0.5, param_text, fontsize=12)
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'final_model_training_curves.png'), dpi=300)
    plt.close()
    
    # 在测试集上评估
    test_metrics, test_labels, test_probs, test_preds = evaluate(model, test_loader, criterion, device)
    
    # 保存结果和模型
    save_final_results(model, best_params, train_history, val_history, test_metrics, test_labels, test_probs, test_preds, args)
    
    return model

def save_final_results(model, best_params, train_history, val_history, test_metrics, test_labels, test_probs, test_preds, args):
    """保存最终结果和可视化"""
    # 保存完整模型
    torch.save(model.state_dict(), os.path.join(args.output_dir, 'final_model_weights.pth'))
    
    # 将 NumPy 类型转换为 Python 原生类型
    def convert_to_python_type(obj):
        if isinstance(obj, np.int64):
            return int(obj)
        elif isinstance(obj, np.float32) or isinstance(obj, np.float64):
            return float(obj)
        return obj
    
    # 将所有可能的 NumPy 类型转换为 Python 类型
    train_history_converted = {k: [convert_to_python_type(vi) for vi in v] for k, v in train_history.items()}
    val_history_converted = {k: [convert_to_python_type(vi) for vi in v] for k, v in val_history.items()}
    test_metrics_converted = {k: convert_to_python_type(v) for k, v in test_metrics.items()}
    
    # 保存结果到 JSON
    final_results = {
        'best_params': best_params,
        'train_history': train_history_converted,
        'val_history': val_history_converted,
        'test_metrics': test_metrics_converted
    }
    
    with open(os.path.join(args.output_dir, 'final_model_results.json'), 'w') as f:
        json.dump(final_results, f, indent=4, default=convert_to_python_type)
    
    # 绘制ROC曲线
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(test_labels, test_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, 'final_model_roc_curve.png'), dpi=300)
    plt.close()
    
    # 绘制混淆矩阵
    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(args.output_dir, 'final_model_confusion_matrix.png'), dpi=300)
    plt.close()
    
    # 打印最终结果
    print("\nFinal Test Set Results:")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"ROC AUC: {test_metrics['roc_auc']:.4f}")
    print(f"PR AUC: {test_metrics['pr_auc']:.4f}")
    print(f"F1 Score: {test_metrics['f1']:.4f}")
    print(f"Sensitivity: {test_metrics['sensitivity']:.4f}")
    print(f"Specificity: {test_metrics['specificity']:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CNN Bayesian Hyperparameter Tuning')
    parser.add_argument('--train_data', type=str, default=(MODEL_DIR / 'sequence_splits/train.txt'), help='Path to training data')
    parser.add_argument('--valid_data', type=str, default=(MODEL_DIR / 'sequence_splits/validation.txt'), help='Path to validation data')
    parser.add_argument('--test_data', type=str, default=(MODEL_DIR / 'sequence_splits/test.txt'), help='Path to test data')
    parser.add_argument('--aa_index_path', type=str, default=(MODEL_DIR / 'features/aaindex6.xlsx'), help='Path to AAIndex features')
    parser.add_argument('--output_dir', type=str, default=str(MODEL_DIR.parent / 'runs/cnn_training'), help='Output directory for results and models')
    parser.add_argument('--epochs', type=int, default=100, help='Max number of training epochs per trial')
    parser.add_argument('--final_epochs', type=int, default=200, help='Epochs for final model training')
    parser.add_argument('--n_trials', type=int, default=1000, help='Number of Bayesian optimization trials')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    best_params, final_model = hyperparameter_tuning(args)