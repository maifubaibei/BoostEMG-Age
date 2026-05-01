#!/usr/bin/env python3
"""
BHaM Dataset - Deep Learning Framework
深度学习研究框架 - 用于SCI论文
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# ============================================
# 1. 数据集类
# ============================================

class BHAMEMGDataset(Dataset):
    """BHaM EMG数据集类"""

    def __init__(self, data_path, participants, test_type='Biodex_EE_MVC',
                 window_size=1000, transform=None, mode='train'):
        self.data_path = Path(data_path) / "BiomechanicsDataset.hdf5"
        self.participants = participants
        self.test_type = test_type
        self.window_size = window_size
        self.transform = transform
        self.mode = mode

        # 预加载数据索引
        self.samples = self._load_sample_indices()

    def _load_sample_indices(self):
        """加载样本索引"""
        samples = []
        for pid in self.participants:
            try:
                with h5py.File(self.data_path, 'r') as f:
                    data_path = f"{pid}/{self.test_type}/Emg/Normalized"
                    data = f[data_path][:]
                    n_samples = data.shape[0]
                    n_windows = n_samples // self.window_size

                    for i in range(n_windows):
                        samples.append((pid, i))
            except Exception as e:
                print(f"[WARNING] Failed to load {pid}: {e}")

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pid, window_idx = self.samples[idx]

        # 加载EMG数据
        with h5py.File(self.data_path, 'r') as f:
            data_path = f"{pid}/{self.test_type}/Emg/Normalized"
            data = f[data_path][:]

        # 提取窗口
        start = window_idx * self.window_size
        end = start + self.window_size
        window = data[start:end, :]

        # 转置以适应CNN: (channels, samples)
        window = window.T

        # 归一化
        window = (window - window.mean()) / (window.std() + 1e-8)

        if self.transform:
            window = self.transform(window)

        return torch.FloatTensor(window)


class BHAMMultiModalDataset(Dataset):
    """多模态数据集（EMG + Force + Joint Angles）"""

    def __init__(self, data_path, participants, test_type='Biodex_EE_MVC',
                 window_size=1000):
        self.data_path = Path(data_path) / "BiomechanicsDataset.hdf5"
        self.participants = participants
        self.test_type = test_type
        self.window_size = window_size

        self.samples = self._load_sample_indices()

    def _load_sample_indices(self):
        """加载样本索引"""
        samples = []
        for pid in self.participants:
            try:
                with h5py.File(self.data_path, 'r') as f:
                    emg_path = f"{pid}/{self.test_type}/Emg/Normalized"
                    data = f[emg_path][:]
                    n_samples = data.shape[0]
                    n_windows = n_samples // self.window_size

                    for i in range(n_windows):
                        samples.append((pid, i))
            except Exception as e:
                print(f"[WARNING] Failed to load {pid}: {e}")

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pid, window_idx = self.samples[idx]

        with h5py.File(self.data_path, 'r') as f:
            # 加载EMG
            emg_path = f"{pid}/{self.test_type}/Emg/Normalized"
            emg = f[emg_path][:]

            # 加载Force
            force_path = f"{pid}/{self.test_type}/Forces/Filtered"
            force = f[force_path][:]

            # 加载Joint Angles
            angle_path = f"{pid}/{self.test_type}/JointAngles/Filtered"
            angles = f[angle_path][:]

        # 提取窗口
        start = window_idx * self.window_size
        end = start + self.window_size

        emg_window = emg[start:end, :].T  # (13, window_size)
        force_window = force[start:end, :].T  # (4, window_size)
        angle_window = angles[start:end, :].T  # (5, window_size)

        # 归一化
        emg_window = (emg_window - emg_window.mean()) / (emg_window.std() + 1e-8)
        force_window = (force_window - force_window.mean()) / (force_window.std() + 1e-8)
        angle_window = (angle_window - angle_window.mean()) / (angle_window.std() + 1e-8)

        return {
            'emg': torch.FloatTensor(emg_window),
            'force': torch.FloatTensor(force_window),
            'angles': torch.FloatTensor(angle_window)
        }


# ============================================
# 2. 深度学习模型
# ============================================

class EMG1DCNN(nn.Module):
    """1D CNN for EMG classification"""

    def __init__(self, n_channels=13, n_classes=2, dropout=0.5):
        super(EMG1DCNN, self).__init__()

        self.conv_blocks = nn.Sequential(
            # Block 1
            nn.Conv1d(n_channels, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            # Block 2
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            # Block 3
            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        x = self.conv_blocks(x)
        x = self.classifier(x)
        return x


class EMGLSTM(nn.Module):
    """LSTM for EMG classification"""

    def __init__(self, n_channels=13, hidden_dim=128, n_layers=2,
                 n_classes=2, dropout=0.3):
        super(EMGLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes)
        )

    def forward(self, x):
        # x: (batch, channels, time) -> (batch, time, channels)
        x = x.transpose(1, 2)

        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)

        # 使用最后时间步
        last_output = lstm_out[:, -1, :]

        # 分类
        output = self.classifier(last_output)
        return output


class EMGCNNLSTM(nn.Module):
    """CNN-LSTM hybrid model"""

    def __init__(self, n_channels=13, hidden_dim=128, n_classes=2, dropout=0.5):
        super(EMGCNNLSTM, self).__init__()

        # CNN特征提取
        self.cnn = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )

        # LSTM时序建模
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes)
        )

    def forward(self, x):
        # CNN特征提取
        cnn_out = self.cnn(x)  # (batch, 128, time')

        cnn_out = cnn_out.transpose(1, 2)  # (batch, time', 128)

        # LSTM时序建模
        lstm_out, _ = self.lstm(cnn_out)

        # 使用最后时间步
        last_output = lstm_out[:, -1, :]

        # 分类
        output = self.classifier(last_output)
        return output


class MultiModalFusion(nn.Module):
    """多模态融合模型"""

    def __init__(self, emg_channels=13, force_channels=4, angle_channels=5,
                 hidden_dim=128, n_classes=2, dropout=0.5):
        super(MultiModalFusion, self).__init__()

        # EMG编码器
        self.emg_encoder = nn.Sequential(
            nn.Conv1d(emg_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        # Force编码器
        self.force_encoder = nn.Sequential(
            nn.Conv1d(force_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        # Angle编码器
        self.angle_encoder = nn.Sequential(
            nn.Conv1d(angle_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(128 + 64 + 64, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes)
        )

    def forward(self, x):
        emg = x['emg']
        force = x['force']
        angles = x['angles']

        # 编码各模态
        emg_feat = self.emg_encoder(emg)
        force_feat = self.force_encoder(force)
        angle_feat = self.angle_encoder(angles)

        # 拼接
        fused = torch.cat([emg_feat, force_feat, angle_feat], dim=1)

        # 分类
        output = self.fusion(fused)
        return output


class AttentionMultiModalFusion(nn.Module):
    """基于注意力的多模态融合"""

    def __init__(self, emg_channels=13, force_channels=4, angle_channels=5,
                 hidden_dim=128, n_classes=2, dropout=0.5):
        super(AttentionMultiModalFusion, self).__init__()

        # 编码器
        self.emg_encoder = nn.Sequential(
            nn.Conv1d(emg_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        self.force_encoder = nn.Sequential(
            nn.Conv1d(force_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        self.angle_encoder = nn.Sequential(
            nn.Conv1d(angle_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        # 注意力权重
        self.attention = nn.Sequential(
            nn.Linear(64 + 32 + 32, 3),
            nn.Softmax(dim=1)
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(64 + 32 + 32, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes)
        )

    def forward(self, x):
        emg = x['emg']
        force = x['force']
        angles = x['angles']

        # 编码
        emg_feat = self.emg_encoder(emg)
        force_feat = self.force_encoder(force)
        angle_feat = self.angle_encoder(angles)

        # 拼接
        features = torch.cat([emg_feat, force_feat, angle_feat], dim=1)

        # 注意力权重
        attn_weights = self.attention(features)

        # 加权特征
        emg_weighted = emg_feat * attn_weights[:, 0:1]
        force_weighted = force_feat * attn_weights[:, 1:2]
        angle_weighted = angle_feat * attn_weights[:, 2:3]

        weighted_features = torch.cat([emg_weighted, force_weighted, angle_weighted], dim=1)

        # 分类
        output = self.classifier(weighted_features)
        return output


# ============================================
# 3. 训练和评估
# ============================================

class Trainer:
    """训练器类"""

    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )

        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy

    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)

                output = self.model(data)
                loss = self.criterion(output, target)

                total_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy

    def train(self, train_loader, val_loader, n_epochs=50, early_stopping=10):
        """完整训练"""
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(n_epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            self.scheduler.step(val_loss)

            print(f'Epoch {epoch+1}/{n_epochs}: '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # 保存最佳模型
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= early_stopping:
                    print(f'Early stopping at epoch {epoch+1}')
                    break

        # 加载最佳模型
        self.model.load_state_dict(torch.load('best_model.pth'))

    def plot_history(self, save_path=None):
        """绘制训练历史"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Loss
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()

        # Accuracy
        axes[1].plot(self.history['val_acc'], label='Val Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Validation Accuracy')
        axes[1].legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()


# ============================================
# 4. 辅助函数
# ============================================

def prepare_labels(participants, label_type='age_group',
                  demographics_path="F:/bham-biomechanics/bham-biomechanics-hand-modeling-dataset/Demographics.csv"):
    """准备标签"""
    import pandas as pd
    demo = pd.read_csv(demographics_path)

    labels = {}
    for pid in participants:
        info = demo[demo['PublishID'] == pid].iloc[0]

        if label_type == 'age_group':
            labels[pid] = 0 if info['Age'] <= 40 else 1
        elif label_type == 'sex':
            labels[pid] = 0 if info['Sex'] == 'Male' else 1
        else:
            raise ValueError(f"Unknown label_type: {label_type}")

    return labels


def create_data_loaders(participants, labels, batch_size=32, **kwargs):
    """创建数据加载器"""
    # 划分训练/验证/测试集
    train_pids, test_pids = train_test_split(participants, test_size=0.2, random_state=42)
    val_pids, test_pids = train_test_split(test_pids, test_size=0.5, random_state=42)

    # 创建数据集
    train_dataset = BHAMEMGDataset(participants=train_pids, **kwargs)
    val_dataset = BHAMEMGDataset(participants=val_pids, **kwargs)
    test_dataset = BHAMEMGDataset(participants=test_pids, **kwargs)

    # 为每个样本分配标签（简化版：使用参与者标签）
    class LabeledDataset(Dataset):
        def __init__(self, dataset, labels):
            self.dataset = dataset
            self.labels = labels

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            pid, window_idx = self.dataset.samples[idx]
            x = self.dataset[idx]
            y = self.labels[pid]
            return x, y

    train_labeled = LabeledDataset(train_dataset, labels)
    val_labeled = LabeledDataset(val_dataset, labels)
    test_labeled = LabeledDataset(test_dataset, labels)

    # 创建数据加载器
    train_loader = DataLoader(train_labeled, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_labeled, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_labeled, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


# ============================================
# 5. 示例使用
# ============================================

def quick_start_deep_learning():
    """快速开始深度学习"""
    print("="*60)
    print("BHaM Dataset - Deep Learning Quick Start")
    print("="*60)

    data_path = "F:/bham-biomechanics/bham-biomechanics-hand-modeling-dataset"

    # 获取参与者列表
    import h5py
    hdf5_path = Path(data_path) / "BiomechanicsDataset.hdf5"
    with h5py.File(hdf5_path, 'r') as f:
        participants = list(f.keys())[:20]  # 先用20个测试

    print(f"[INFO] Working with {len(participants)} participants")

    # 准备标签
    labels = prepare_labels(participants, label_type='age_group', demographics_path=data_path + "/Demographics.csv")

    # 创建数据加载器
    train_loader, val_loader, test_loader = create_data_loaders(
        participants=participants,
        labels=labels,
        data_path=data_path,
        test_type='Biodex_EE_MVC',
        window_size=1000,
        batch_size=16
    )

    # 创建模型
    model = EMG1DCNN(n_channels=13, n_classes=2, dropout=0.5)
    print(f"[INFO] Created model: {model.__class__.__name__}")

    # 训练
    trainer = Trainer(model)
    print("\n[INFO] Starting training...")
    trainer.train(train_loader, val_loader, n_epochs=20, early_stopping=5)

    # 绘制训练历史
    trainer.plot_history(save_path='training_history.png')

    # 测试
    print("\n[INFO] Evaluating on test set...")
    test_loss, test_acc = trainer.validate(test_loader)
    print(f"[RESULTS] Test Accuracy: {test_acc:.2f}%")

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Try different architectures (LSTM, CNN-LSTM)")
    print("2. Implement multi-modal fusion")
    print("3. Add attention mechanisms")
    print("4. Perform cross-dataset transfer learning")
    print("5. Implement interpretability methods")

    return trainer


if __name__ == "__main__":
    trainer = quick_start_deep_learning()
