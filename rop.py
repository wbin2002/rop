import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import warnings
import pickle  # 新增：用于保存模型结果
import json    # 新增：用于保存配置
warnings.filterwarnings('ignore')

# 深度学习相关
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
import torch.nn.functional as F

# 机器学习相关
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, precision_recall_curve, average_precision_score
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# ==================== 新增：模型保存和加载功能 ====================

class ModelManager:
    """模型管理器：负责保存和加载模型及相关数据"""
    
    def __init__(self, base_dir="saved_models"):
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)
        
    def save_model(self, model_name, model, history, results, metadata=None):
        """保存模型及其相关数据"""
        model_dir = os.path.join(self.base_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        # 1. 保存模型权重
        model_path = os.path.join(model_dir, f"{model_name}_weights.pth")
        torch.save(model.state_dict(), model_path)
        
        # 2. 保存训练历史
        history_path = os.path.join(model_dir, f"{model_name}_history.pkl")
        with open(history_path, 'wb') as f:
            pickle.dump(history, f)
        
        # 3. 保存结果
        results_path = os.path.join(model_dir, f"{model_name}_results.pkl")
        with open(results_path, 'wb') as f:
            # 保存时去掉model对象，因为它不可序列化
            results_to_save = {k: v for k, v in results.items() if k != 'model'}
            pickle.dump(results_to_save, f)
        
        # 4. 保存元数据
        if metadata:
            metadata_path = os.path.join(model_dir, f"{model_name}_metadata.json")
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        print(f"模型 {model_name} 已保存到 {model_dir}/")
        return model_dir
    
    def load_model(self, model_name, model_class, device):
        """加载已保存的模型"""
        model_dir = os.path.join(self.base_dir, model_name)
        
        if not os.path.exists(model_dir):
            print(f"模型 {model_name} 的保存目录不存在")
            return None, None, None
        
        try:
            # 1. 加载模型权重
            model_path = os.path.join(model_dir, f"{model_name}_weights.pth")
            if not os.path.exists(model_path):
                print(f"模型权重文件不存在: {model_path}")
                return None, None, None
            
            # 创建模型实例
            model = model_class().to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            
            # 2. 加载训练历史
            history_path = os.path.join(model_dir, f"{model_name}_history.pkl")
            if os.path.exists(history_path):
                with open(history_path, 'rb') as f:
                    history = pickle.load(f)
            else:
                history = None
                print(f"训练历史文件不存在: {history_path}")
            
            # 3. 加载结果
            results_path = os.path.join(model_dir, f"{model_name}_results.pkl")
            if os.path.exists(results_path):
                with open(results_path, 'rb') as f:
                    results = pickle.load(f)
                results['model'] = model  # 添加模型对象到结果
            else:
                results = None
                print(f"结果文件不存在: {results_path}")
            
            print(f"模型 {model_name} 已从 {model_dir}/ 加载")
            return model, history, results
            
        except Exception as e:
            print(f"加载模型 {model_name} 时出错: {e}")
            return None, None, None
    
    def list_saved_models(self):
        """列出所有已保存的模型"""
        if not os.path.exists(self.base_dir):
            print(f"保存目录不存在: {self.base_dir}")
            return []
        
        models = []
        for item in os.listdir(self.base_dir):
            item_path = os.path.join(self.base_dir, item)
            if os.path.isdir(item_path):
                # 检查是否包含权重文件
                weight_file = os.path.join(item_path, f"{item}_weights.pth")
                if os.path.exists(weight_file):
                    models.append(item)
        
        return models
    
    def delete_model(self, model_name):
        """删除已保存的模型"""
        model_dir = os.path.join(self.base_dir, model_name)
        if os.path.exists(model_dir):
            import shutil
            shutil.rmtree(model_dir)
            print(f"模型 {model_name} 已删除")
            return True
        else:
            print(f"模型 {model_name} 不存在")
            return False

def save_model_checkpoint(model_name, model, epoch, optimizer, history, 
                         val_loss, val_acc, save_dir="model_checkpoints"):
    """保存训练检查点"""
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history,
        'val_loss': val_loss,
        'val_acc': val_acc,
        'model_name': model_name
    }
    
    checkpoint_path = os.path.join(save_dir, f"{model_name}_epoch_{epoch}.pth")
    torch.save(checkpoint, checkpoint_path)
    
    # 同时保存最佳模型
    best_model_path = os.path.join(save_dir, f"{model_name}_best.pth")
    if not os.path.exists(best_model_path) or val_acc > checkpoint.get('best_val_acc', 0):
        checkpoint['best_val_acc'] = val_acc
        torch.save(checkpoint, best_model_path)
    
    return checkpoint_path

def load_model_checkpoint(model_name, model_class, device, checkpoint_path=None, 
                         save_dir="model_checkpoints", load_best=False):
    """从检查点加载模型"""
    if checkpoint_path is None:
        if load_best:
            checkpoint_path = os.path.join(save_dir, f"{model_name}_best.pth")
        else:
            # 找到最新的检查点
            checkpoints = []
            if os.path.exists(save_dir):
                for f in os.listdir(save_dir):
                    if f.startswith(f"{model_name}_epoch_") and f.endswith('.pth'):
                        checkpoints.append(f)
            
            if not checkpoints:
                print(f"没有找到 {model_name} 的检查点")
                return None, None, None
            
            # 按epoch排序
            checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
            checkpoint_path = os.path.join(save_dir, checkpoints[-1])
    
    if not os.path.exists(checkpoint_path):
        print(f"检查点文件不存在: {checkpoint_path}")
        return None, None, None
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # 创建模型实例
        model = model_class().to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 创建优化器
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"从 {checkpoint_path} 加载检查点，epoch: {checkpoint['epoch']}, "
              f"val_acc: {checkpoint.get('val_acc', 'N/A')}")
        
        return model, optimizer, checkpoint
        
    except Exception as e:
        print(f"加载检查点时出错: {e}")
        return None, None, None

# ==================== 1. 数据加载和预处理 ====================
class ROPSDataset(Dataset):
    """自定义ROP数据集类 - 支持可变图片数量，限制每个患者最多200张图片，超过200张的随机取样"""
    
    def __init__(self, dataframe, img_dir, transform=None, mode='train', max_images_per_patient=200):
        """
        dataframe: 包含患者信息和标签的DataFrame
        img_dir: 图片文件夹路径
        transform: 图像转换
        mode: 'train'或'test'
        max_images_per_patient: 每个患者最多使用的图片数量
        """
        self.dataframe = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.mode = mode
        self.max_images_per_patient = max_images_per_patient
        
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        patient_name = row['姓名']
        
        # 加载表格数据
        clinical_features = self._get_clinical_features(row)
        
        # 加载图片 - 使用最多200张图片，超过200张的随机取样
        images = self._load_patient_images(patient_name)
        
        # 获取标签
        if self.mode != 'test':
            # 手术决策标签 (是否需要治疗)
            if pd.isna(row['是否需要手术']):
                surgery_label = 0  # 不需要治疗
            else:
                surgery_label = 1  # 需要治疗
            
            # 手术预后标签 (是否需要二次手术)
            if surgery_label == 1:
                if pd.isna(row['是否需要二次手术']):
                    prognosis_label = 0  # 一次手术
                else:
                    prognosis_label = 1  # 二次手术
            else:
                prognosis_label = 0  # 不需要手术
            
            return clinical_features, images, surgery_label, prognosis_label
        else:
            return clinical_features, images, patient_name
    
    def _get_clinical_features(self, row):
        """提取临床特征"""
        features = []
        
        # 心血管指标
        features.append(1 if str(row['先天性心脏病']) == '是' else 0)
        features.append(1 if str(row['动脉导管未闭']) == '是' else 0)
        features.append(1 if str(row['新生儿持续性肺动脉高压']) == '是' else 0)
        
        # 贫血情况（住院期间血红蛋白最低值）
        try:
            hemoglobin = float(row['贫血情况（住院期间血红蛋白最低值）'])
            features.append(hemoglobin)
        except:
            features.append(0)
        
        # 糖尿病指标
        # 母孕期情况 - 妊娠期糖尿病
        if isinstance(row['母孕期情况（妊娠期高血压、糖尿病、前置胎盘、妊娠期贫血）'], str) and '妊娠期糖尿病' in row['母孕期情况（妊娠期高血压、糖尿病、前置胎盘、妊娠期贫血）']:
            features.append(1)
        else:
            features.append(0)
        
        # 出院诊断 - 糖尿病母亲的婴儿综合征
        if isinstance(row['出院诊断'], str) and '糖尿病母亲的婴儿综合征' in row['出院诊断']:
            features.append(1)
        else:
            features.append(0)
        
        return torch.FloatTensor(features)
    
    def _load_patient_images(self, patient_name):
        """加载患者的所有ROP图片，最多使用200张，超过200张的随机取样"""
        patient_dir = os.path.join(self.img_dir, patient_name)
        
        images_list = []
        
        if os.path.exists(patient_dir):
            img_files = [f for f in os.listdir(patient_dir) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            
            # 如果图片数量超过限制，随机取样
            if len(img_files) > self.max_images_per_patient:
                # 随机选择200张图片
                selected_img_files = np.random.choice(img_files, size=self.max_images_per_patient, replace=False)
                img_files = list(selected_img_files)
            
            if len(img_files) == 0:
                # 如果没有图片，创建一个空白图片
                empty_image = torch.zeros(3, 224, 224)
                images_list.append(empty_image)
            else:
                # 加载所有可用图片（最多200张，已随机选取）
                for img_file in img_files:
                    img_path = os.path.join(patient_dir, img_file)
                    try:
                        image = Image.open(img_path).convert('RGB')
                        if self.transform:
                            image = self.transform(image)
                        else:
                            # 默认转换
                            transform_default = transforms.Compose([
                                transforms.Resize((224, 224)),
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                                   std=[0.229, 0.224, 0.225])
                            ])
                            image = transform_default(image)
                        
                        images_list.append(image)
                    except:
                        # 如果加载失败，跳过
                        continue
        
        else:
            # 如果文件夹不存在，创建一个空白图片
            empty_image = torch.zeros(3, 224, 224)
            images_list.append(empty_image)
        
        # 如果图片数量不足目标数量，重复最后一张图片
        if len(images_list) == 0:
            images_list.append(torch.zeros(3, 224, 224))
        
        # 将所有图片堆叠成张量
        images_tensor = torch.stack(images_list)
        
        return images_tensor

# ==================== 2. 多模态模型架构 ====================

class MultiModalModel1(nn.Module):
    """多模态模型1: 早期融合 + 注意力机制 - 支持可变图片数量"""
    
    def __init__(self, clinical_dim=6, num_classes=2):
        super(MultiModalModel1, self).__init__()
        
        # 图像特征提取器
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        
        # 临床特征处理
        self.clinical_fc = nn.Sequential(
            nn.Linear(clinical_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 128)
        )
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(128 + 128, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        
        # 分类器
        self.classifier_surgery = nn.Sequential(
            nn.Linear(128 + 128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
        
        self.classifier_prognosis = nn.Sequential(
            nn.Linear(128 + 128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, clinical_features, images):
        batch_size = images.shape[0]
        num_images = images.shape[1]  # 动态获取图片数量
        
        # 处理每张图片
        image_features_list = []
        for i in range(num_images):
            img_feat = self.image_encoder(images[:, i, :, :, :])
            image_features_list.append(img_feat)
        
        image_features = torch.stack(image_features_list, dim=1)
        
        # 临床特征
        clinical_features = self.clinical_fc(clinical_features)
        
        # 为每张图片添加临床特征
        clinical_features_expanded = clinical_features.unsqueeze(1).repeat(1, num_images, 1)
        combined_features = torch.cat([image_features, clinical_features_expanded], dim=-1)
        
        # 注意力权重
        attention_weights = self.attention(combined_features)
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # 加权融合
        weighted_features = (combined_features * attention_weights).sum(dim=1)
        
        # 分类
        surgery_output = self.classifier_surgery(weighted_features)
        prognosis_output = self.classifier_prognosis(weighted_features)
        
        return surgery_output, prognosis_output

class MultiModalModel2(nn.Module):
    """多模态模型2: 晚期融合 + 双向LSTM - 支持可变图片数量"""
    
    def __init__(self, clinical_dim=6, num_classes=2):
        super(MultiModalModel2, self).__init__()
        
        # 简化图像编码器
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        # LSTM处理图像序列
        self.lstm = nn.LSTM(128, 64, bidirectional=True, batch_first=True)
        
        # 临床特征处理
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 128)
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(128 + 128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        
        # 分类器
        self.classifier_surgery = nn.Linear(64, num_classes)
        self.classifier_prognosis = nn.Linear(64, num_classes)
    
    def forward(self, clinical_features, images):
        batch_size = images.shape[0]
        num_images = images.shape[1]  # 动态获取图片数量
        
        # 提取图像特征
        img_features_list = []
        for i in range(num_images):
            img_feat = self.image_encoder(images[:, i, :, :, :])
            img_features_list.append(img_feat)
        
        img_features = torch.stack(img_features_list, dim=1)
        
        # LSTM处理
        lstm_out, _ = self.lstm(img_features)
        img_pooled = torch.mean(lstm_out, dim=1)
        
        # 临床特征
        clinical_encoded = self.clinical_encoder(clinical_features)
        
        # 融合
        combined = torch.cat([img_pooled, clinical_encoded], dim=1)
        fused = self.fusion(combined)
        
        # 分类
        surgery_output = self.classifier_surgery(fused)
        prognosis_output = self.classifier_prognosis(fused)
        
        return surgery_output, prognosis_output

class MultiModalModel3(nn.Module):
    """多模态模型3: Transformer融合 - 支持可变图片数量"""
    
    def __init__(self, clinical_dim=6, num_classes=2):
        super(MultiModalModel3, self).__init__()
        
        # 简化图像特征提取
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        # 简化Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(128)
        
        # 临床特征处理
        self.clinical_proj = nn.Linear(clinical_dim, 128)
        
        # 分类器
        self.classifier_surgery = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
        
        self.classifier_prognosis = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, clinical_features, images):
        batch_size = images.shape[0]
        num_images = images.shape[1]  # 动态获取图片数量
        
        # 图像特征
        img_features_list = []
        for i in range(num_images):
            img_feat = self.image_encoder(images[:, i, :, :, :])
            img_features_list.append(img_feat)
        
        img_features = torch.stack(img_features_list, dim=1)
        
        # 临床特征投影
        clinical_projected = self.clinical_proj(clinical_features).unsqueeze(1)
        
        # 组合特征
        combined = torch.cat([clinical_projected, img_features], dim=1)
        
        # Transformer处理
        combined = combined.permute(1, 0, 2)
        combined = self.pos_encoder(combined)
        transformer_out = self.transformer(combined)
        
        # 取CLS token (临床特征)
        cls_token = transformer_out[0]
        
        # 分类
        surgery_output = self.classifier_surgery(cls_token)
        prognosis_output = self.classifier_prognosis(cls_token)
        
        return surgery_output, prognosis_output

class MultiModalModel4(nn.Module):
    """多模态模型4: 双塔结构 - 支持可变图片数量"""
    
    def __init__(self, clinical_dim=6, num_classes=2):
        super(MultiModalModel4, self).__init__()
        
        # 简化图像塔
        self.image_tower = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        # 临床塔
        self.clinical_tower = nn.Sequential(
            nn.Linear(clinical_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        
        # 融合分类器
        self.fusion_surgery = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
        
        self.fusion_prognosis = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, clinical_features, images):
        batch_size = images.shape[0]
        num_images = images.shape[1]  # 动态获取图片数量
        
        # 图像特征 (平均池化)
        img_features_list = []
        for i in range(num_images):
            img_feat = self.image_tower(images[:, i, :, :, :])
            img_features_list.append(img_feat)
        
        img_features = torch.stack(img_features_list, dim=1)
        img_pooled = torch.mean(img_features, dim=1)
        
        # 临床特征
        clinical_encoded = self.clinical_tower(clinical_features)
        
        # 融合
        combined = torch.cat([img_pooled, clinical_encoded], dim=1)
        
        # 分类
        surgery_output = self.fusion_surgery(combined)
        prognosis_output = self.fusion_prognosis(combined)
        
        return surgery_output, prognosis_output

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

# ==================== 3. 自定义collate函数处理变长序列 ====================

def dynamic_collate_fn(batch):
    """自定义collate函数处理变长图片序列"""
    clinical_features = []
    images = []
    surgery_labels = []
    prognosis_labels = []
    patient_names = []
    
    for item in batch:
        clinical_features.append(item[0])
        images.append(item[1])
        
        if len(item) > 2:  # 训练模式
            surgery_labels.append(item[2])
            prognosis_labels.append(item[3])
        else:  # 测试模式
            patient_names.append(item[2])
    
    # 堆叠临床特征
    clinical_features = torch.stack(clinical_features)
    
    # 处理图片 - 找到最大图片数量并填充
    max_images = max([img.shape[0] for img in images])
    padded_images = []
    
    for img in images:
        num_images = img.shape[0]
        if num_images < max_images:
            # 如果图片数量不足，用零张量填充
            padding = torch.zeros(max_images - num_images, 3, 224, 224)
            padded_img = torch.cat([img, padding], dim=0)
        else:
            padded_img = img
        padded_images.append(padded_img)
    
    images = torch.stack(padded_images)
    
    if surgery_labels:  # 训练模式
        surgery_labels = torch.tensor(surgery_labels, dtype=torch.long)
        prognosis_labels = torch.tensor(prognosis_labels, dtype=torch.long)
        return clinical_features, images, surgery_labels, prognosis_labels
    else:  # 测试模式
        return clinical_features, images, patient_names

# ==================== 4. 训练和评估函数 ====================

def train_epoch(model, dataloader, criterion_surgery, criterion_prognosis, 
                optimizer, device, epoch, total_epochs):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    surgery_correct = 0
    prognosis_correct = 0
    total_samples = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{total_epochs}')
    for batch_idx, (clinical, images, surgery_labels, prognosis_labels) in enumerate(pbar):
        clinical = clinical.to(device)
        images = images.to(device)
        surgery_labels = surgery_labels.to(device)
        prognosis_labels = prognosis_labels.to(device)
        
        optimizer.zero_grad()
        
        surgery_output, prognosis_output = model(clinical, images)
        
        # 计算损失（带类别权重）
        loss_surgery = criterion_surgery(surgery_output, surgery_labels)
        loss_prognosis = criterion_prognosis(prognosis_output, prognosis_labels)
        loss = loss_surgery + 0.5 * loss_prognosis
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        # 计算准确率
        _, surgery_preds = torch.max(surgery_output, 1)
        _, prognosis_preds = torch.max(prognosis_output, 1)
        
        surgery_correct += (surgery_preds == surgery_labels).sum().item()
        prognosis_correct += (prognosis_preds == prognosis_labels).sum().item()
        total_samples += surgery_labels.size(0)
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'surgery_acc': f'{surgery_correct/total_samples:.4f}',
            'prognosis_acc': f'{prognosis_correct/total_samples:.4f}'
        })
    
    avg_loss = total_loss / len(dataloader)
    surgery_acc = surgery_correct / total_samples
    prognosis_acc = prognosis_correct / total_samples
    
    return avg_loss, surgery_acc, prognosis_acc

def evaluate(model, dataloader, criterion_surgery, criterion_prognosis, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    surgery_correct = 0
    prognosis_correct = 0
    total_samples = 0
    
    all_surgery_preds = []
    all_surgery_labels = []
    all_prognosis_preds = []
    all_prognosis_labels = []
    all_surgery_probs = []
    all_prognosis_probs = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Evaluating')
        for clinical, images, surgery_labels, prognosis_labels in pbar:
            clinical = clinical.to(device)
            images = images.to(device)
            surgery_labels = surgery_labels.to(device)
            prognosis_labels = prognosis_labels.to(device)
            
            surgery_output, prognosis_output = model(clinical, images)
            
            loss_surgery = criterion_surgery(surgery_output, surgery_labels)
            loss_prognosis = criterion_prognosis(prognosis_output, prognosis_labels)
            loss = loss_surgery + 0.5 * loss_prognosis
            
            total_loss += loss.item()
            
            # 获取预测结果和概率
            surgery_probs = F.softmax(surgery_output, dim=1)
            prognosis_probs = F.softmax(prognosis_output, dim=1)
            
            _, surgery_preds = torch.max(surgery_output, 1)
            _, prognosis_preds = torch.max(prognosis_output, 1)
            
            surgery_correct += (surgery_preds == surgery_labels).sum().item()
            prognosis_correct += (prognosis_preds == prognosis_labels).sum().item()
            total_samples += surgery_labels.size(0)
            
            all_surgery_preds.extend(surgery_preds.cpu().numpy())
            all_surgery_labels.extend(surgery_labels.cpu().numpy())
            all_prognosis_preds.extend(prognosis_preds.cpu().numpy())
            all_prognosis_labels.extend(prognosis_labels.cpu().numpy())
            all_surgery_probs.extend(surgery_probs[:, 1].cpu().numpy())  # 需要治疗的概率
            all_prognosis_probs.extend(prognosis_probs[:, 1].cpu().numpy())  # 需要二次手术的概率
    
    avg_loss = total_loss / len(dataloader)
    surgery_acc = surgery_correct / total_samples
    prognosis_acc = prognosis_correct / total_samples
    
    # 计算F1分数
    surgery_f1 = f1_score(all_surgery_labels, all_surgery_preds, average='weighted')
    prognosis_f1 = f1_score(all_prognosis_labels, all_prognosis_preds, average='weighted')
    
    return (avg_loss, surgery_acc, prognosis_acc, surgery_f1, prognosis_f1,
            all_surgery_preds, all_surgery_labels, all_surgery_probs,
            all_prognosis_preds, all_prognosis_labels, all_prognosis_probs)

# ==================== 5. 数据处理函数 ====================

def create_stratify_column(df):
    """创建多层分层抽样的标签列"""
    # 图片数量分段
    def get_img_segment(count):
        if count < 50:
            return 0
        elif 50 <= count < 100:
            return 1
        elif 100 <= count < 150:
            return 2
        elif 150 <= count < 200:
            return 3
        else:
            return 4
    
    # 创建组合标签
    df['img_segment'] = df['img_count'].apply(get_img_segment)
    
    # 创建多层分层标签
    stratify_col = []
    for idx, row in df.iterrows():
        # 标签格式: 手术决策_预后_图片数量分段
        surgery_label = int(row['surgery_label'])
        prognosis_label = int(row['prognosis_label'])
        img_segment = int(row['img_segment'])
        
        # 编码方式: surgery_label * 100 + prognosis_label * 10 + img_segment
        combined_label = surgery_label * 100 + prognosis_label * 10 + img_segment
        stratify_col.append(combined_label)
    
    return stratify_col

def ensure_secondary_surgery_in_splits(df_with_secondary, df_without_secondary, test_size=0.2, val_size=0.25):
    """
    确保训练集、验证集和测试集中至少有一个二次手术案例
    修复版：处理二次手术案例数量不足的情况
    """
    # 首先从有二次手术的患者中分配
    secondary_indices = df_with_secondary.index.tolist()
    
    # 初始化各集合
    train_secondary = []
    val_secondary = []
    test_secondary = []
    
    # 根据二次手术案例数量进行分配
    if len(secondary_indices) >= 3:
        # 有足够的二次手术案例，每个集合分一个
        test_secondary = [secondary_indices[0]]
        val_secondary = [secondary_indices[1]]
        train_secondary = [secondary_indices[2]]
        remaining_secondary = secondary_indices[3:]
    elif len(secondary_indices) == 2:
        # 只有2个二次手术案例，测试集和验证集各一个，训练集没有
        test_secondary = [secondary_indices[0]]
        val_secondary = [secondary_indices[1]]
        train_secondary = []
        remaining_secondary = []
    elif len(secondary_indices) == 1:
        # 只有1个二次手术案例，放在测试集
        test_secondary = [secondary_indices[0]]
        val_secondary = []
        train_secondary = []
        remaining_secondary = []
    else:
        # 没有二次手术案例
        test_secondary = []
        val_secondary = []
        train_secondary = []
        remaining_secondary = []
    
    # 如果还有剩余的二次手术案例，进行常规分层抽样
    if remaining_secondary:
        # 从剩余的二次手术案例中进行常规划分
        temp_df = df_with_secondary.loc[remaining_secondary]
        temp_indices = temp_df.index.tolist()
        
        if len(temp_indices) >= 2:  # 确保有足够的样本进行分割
            # 划分为训练+验证和测试
            train_val_temp, test_temp = train_test_split(
                temp_indices, test_size=test_size, random_state=SEED
            )
            
            if len(train_val_temp) >= 2:  # 确保训练+验证集有足够的样本
                # 再把训练+验证集划分为训练集和验证集
                train_temp, val_temp = train_test_split(
                    train_val_temp, test_size=val_size, random_state=SEED*2
                )
                
                # 合并到已有集合
                train_secondary.extend(train_temp)
                val_secondary.extend(val_temp)
            else:
                # 如果训练+验证集样本太少，全部加入训练集
                train_secondary.extend(train_val_temp)
            
            test_secondary.extend(test_temp)
        else:
            # 如果剩余样本太少，全部加入训练集
            train_secondary.extend(temp_indices)
    
    # 对没有二次手术的患者进行常规分层抽样
    non_secondary_indices = df_without_secondary.index.tolist()
    if non_secondary_indices:
        if len(non_secondary_indices) >= 2:  # 确保有足够的样本进行分割
            # 划分为训练+验证和测试
            train_val_non, test_non = train_test_split(
                non_secondary_indices, test_size=test_size, random_state=SEED
            )
            
            if len(train_val_non) >= 2:  # 确保训练+验证集有足够的样本
                # 再把训练+验证集划分为训练集和验证集
                train_non, val_non = train_test_split(
                    train_val_non, test_size=val_size, random_state=SEED*2
                )
            else:
                # 如果训练+验证集样本太少，全部作为训练集
                train_non = train_val_non
                val_non = []
        else:
            # 如果非二次手术样本太少，全部作为训练集
            train_non = non_secondary_indices
            val_non = []
            test_non = []
    else:
        train_non, val_non, test_non = [], [], []
    
    # 合并所有索引
    train_idx = train_secondary + train_non
    val_idx = val_secondary + val_non
    test_idx = test_secondary + test_non
    
    # 确保所有集合都有样本
    if len(train_idx) == 0 and len(val_idx) == 0 and len(test_idx) == 0:
        # 如果所有集合都为空，将所有数据放入训练集
        train_idx = df_with_secondary.index.tolist() + df_without_secondary.index.tolist()
        val_idx = []
        test_idx = []
    elif len(train_idx) == 0 and len(test_idx) == 0:
        # 如果训练集和测试集都为空，将所有数据放入训练集
        train_idx = df_with_secondary.index.tolist() + df_without_secondary.index.tolist()
        val_idx = []
    elif len(train_idx) == 0:
        # 如果训练集为空，将验证集和测试集合并到训练集
        train_idx.extend(val_idx)
        val_idx = []
    elif len(val_idx) == 0:
        # 如果验证集为空，将验证集样本加入训练集
        train_idx.extend(val_idx)
        val_idx = []
    elif len(test_idx) == 0:
        # 如果测试集为空，将测试集样本加入训练集
        train_idx.extend(test_idx)
        test_idx = []
    
    # 创建DataFrame
    df = pd.concat([df_with_secondary, df_without_secondary]).sort_index()
    train_df = df.loc[train_idx].reset_index(drop=True) if train_idx else pd.DataFrame(columns=df.columns)
    val_df = df.loc[val_idx].reset_index(drop=True) if val_idx else pd.DataFrame(columns=df.columns)
    test_df = df.loc[test_idx].reset_index(drop=True) if test_idx else pd.DataFrame(columns=df.columns)
    
    return train_df, val_df, test_df

def prepare_data():
    """准备数据 - 使用多层分层抽样进行数据集划分，确保各集合有二次手术案例"""
    DATA_PATH = 'd:/rop/data'
    IMG_DIR = os.path.join(DATA_PATH, '图片')
    EXCEL_PATH = os.path.join(DATA_PATH, '目录.xlsx')
    
    print("=" * 50)
    print("1. 加载和预处理数据...")
    
    df = pd.read_excel(EXCEL_PATH)
    
    # 创建标签列
    df['surgery_label'] = df['是否需要手术'].apply(lambda x: 0 if pd.isna(x) else 1)
    df['prognosis_label'] = 0
    mask = df['surgery_label'] == 1
    df.loc[mask, 'prognosis_label'] = df.loc[mask, '是否需要二次手术'].apply(
        lambda x: 0 if pd.isna(x) else 1
    )
    
    print(f"总病例数: {len(df)}")
    print(f"不需要治疗: {(df['surgery_label'] == 0).sum()}")
    print(f"需要治疗: {(df['surgery_label'] == 1).sum()}")
    
    # 统计需要治疗的患者中，需要二次手术的比例
    need_treatment = df[df['surgery_label'] == 1]
    need_first = (need_treatment['prognosis_label'] == 0).sum()
    need_second = (need_treatment['prognosis_label'] == 1).sum()
    
    print(f"其中需要一次治疗: {need_first}")
    print(f"需要二次治疗: {need_second}")
    
    # 统计图片数量分布
    print("\n2. 统计图片数量分布...")
    img_counts = []
    for idx, row in df.iterrows():
        patient_name = row['姓名']
        patient_dir = os.path.join(IMG_DIR, patient_name)
        if os.path.exists(patient_dir):
            img_files = [f for f in os.listdir(patient_dir) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            img_counts.append(len(img_files))
        else:
            img_counts.append(0)
    
    df['img_count'] = img_counts
    print(f"图片数量统计:")
    print(f"  最小图片数: {min(img_counts)}")
    print(f"  最大图片数: {max(img_counts)}")
    print(f"  平均图片数: {np.mean(img_counts):.2f}")
    print(f"  中位数图片数: {np.median(img_counts)}")
    
    # 显示图片数量分段统计
    segments = []
    for count in img_counts:
        if count < 50:
            segments.append('0-49')
        elif 50 <= count < 100:
            segments.append('50-99')
        elif 100 <= count < 150:
            segments.append('100-149')
        elif 150 <= count < 200:
            segments.append('150-199')
        else:
            segments.append('200+')
    
    segment_counts = pd.Series(segments).value_counts()
    print(f"\n图片数量分段统计:")
    for seg, count in segment_counts.items():
        print(f"  {seg}张: {count}例")
    
    # 分离有二次手术和无二次手术的患者
    df_with_secondary = df[(df['surgery_label'] == 1) & (df['prognosis_label'] == 1)]
    df_without_secondary = df[(df['surgery_label'] == 0) | ((df['surgery_label'] == 1) & (df['prognosis_label'] == 0))]
    
    print(f"\n有二次手术的患者: {len(df_with_secondary)} 例")
    print(f"无二次手术的患者: {len(df_without_secondary)} 例")
    
    # 执行确保二次手术案例的分层抽样
    print("\n3. 执行确保二次手术案例的数据集划分...")
    train_df, val_df, test_df = ensure_secondary_surgery_in_splits(
        df_with_secondary, df_without_secondary, test_size=0.2, val_size=0.25
    )
    
    print(f"训练集大小: {len(train_df)}")
    print(f"验证集大小: {len(val_df)}")
    print(f"测试集大小: {len(test_df)}")
    
    # 验证各集合中是否有二次手术案例
    print("\n4. 验证各集合中的二次手术案例分布...")
    
    def check_secondary_surgery(name, df_subset):
        if df_subset.empty:
            print(f"{name}集 - 空集")
            return True  # 空集不报错
        
        surgery_cases = df_subset[df_subset['surgery_label'] == 1]
        secondary_cases = surgery_cases[surgery_cases['prognosis_label'] == 1]
        print(f"{name}集 - 总病例: {len(df_subset)}, 手术病例: {len(surgery_cases)}, 二次手术: {len(secondary_cases)} 例")
        return len(secondary_cases) > 0
    
    has_train_secondary = check_secondary_surgery("训练", train_df)
    has_val_secondary = check_secondary_surgery("验证", val_df)
    has_test_secondary = check_secondary_surgery("测试", test_df)
    
    if not has_train_secondary and len(train_df) > 0:
        print("警告: 训练集中没有二次手术案例！")
    if not has_val_secondary and len(val_df) > 0:
        print("警告: 验证集中没有二次手术案例！")
    if not has_test_secondary and len(test_df) > 0:
        print("警告: 测试集中没有二次手术案例！")
    
    print("\n5. 验证分层效果...")
    
    def print_distribution(name, df_subset):
        if df_subset.empty:
            print(f"{name}集 - 空集")
            return
        
        print(f"{name}集分布:")
        print(f"  手术决策: 不需要治疗={(df_subset['surgery_label'] == 0).sum()}, "
              f"需要治疗={(df_subset['surgery_label'] == 1).sum()}")
        need_treatment_subset = df_subset[df_subset['surgery_label'] == 1]
        need_first = (need_treatment_subset['prognosis_label'] == 0).sum()
        need_second = (need_treatment_subset['prognosis_label'] == 1).sum()
        print(f"  预后: 一次手术={need_first}, 二次手术={need_second}")
        
        # 图片数量分段分布
        segments_subset = []
        for count in df_subset['img_count']:
            if count < 50:
                segments_subset.append('0-49')
            elif 50 <= count < 100:
                segments_subset.append('50-99')
            elif 100 <= count < 150:
                segments_subset.append('100-149')
            elif 150 <= count < 200:
                segments_subset.append('150-199')
            else:
                segments_subset.append('200+')
        
        segment_dist = pd.Series(segments_subset).value_counts()
        print(f"  图片数量分段: {dict(segment_dist)}")
        print()
    
    print_distribution("训练", train_df)
    print_distribution("验证", val_df)
    print_distribution("测试", test_df)
    
    # 数据增强
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(degrees=5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 创建数据集
    print("\n6. 创建数据集和数据加载器...")
    
    # 检查数据集是否为空
    if train_df.empty:
        print("警告: 训练集为空，无法继续训练")
        return None, None, None, train_df, val_df, test_df, None, None
    
    train_dataset = ROPSDataset(train_df, IMG_DIR, train_transform, 'train', max_images_per_patient=200)
    val_dataset = ROPSDataset(val_df, IMG_DIR, val_transform, 'train', max_images_per_patient=200) if not val_df.empty else None
    test_dataset = ROPSDataset(test_df, IMG_DIR, val_transform, 'train', max_images_per_patient=200) if not test_df.empty else None
    
    # 计算类别权重（基于训练集）
    surgery_weights = compute_class_weight('balanced', classes=[0, 1], y=train_df['surgery_label'])
    prognosis_mask = train_df['surgery_label'] == 1
    if prognosis_mask.sum() > 0:
        prognosis_weights = compute_class_weight('balanced', 
                                               classes=[0, 1], 
                                               y=train_df[prognosis_mask]['prognosis_label'])
    else:
        # 如果训练集中没有手术案例，使用默认权重
        prognosis_weights = np.array([1.0, 1.0])
    
    print(f"手术类别权重: {surgery_weights}")
    print(f"预后类别权重: {prognosis_weights}")
    
    # 为训练集创建加权采样器
    sample_weights = []
    for idx, row in train_df.iterrows():
        weight = surgery_weights[row['surgery_label']]
        if row['surgery_label'] == 1:
            # 检查是否有有效的预后标签
            if row['prognosis_label'] < len(prognosis_weights):
                weight *= prognosis_weights[row['prognosis_label']] * 2
            else:
                weight *= 1.0  # 默认权重
        sample_weights.append(weight)
    
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=4, sampler=sampler,
        num_workers=0, pin_memory=True, collate_fn=dynamic_collate_fn
    )
    
    val_loader = None
    if val_dataset is not None and not val_df.empty:
        val_loader = DataLoader(
            val_dataset, batch_size=4, shuffle=False,
            num_workers=0, pin_memory=True, collate_fn=dynamic_collate_fn
        )
    else:
        print("验证集为空，将使用训练集进行验证")
        val_loader = DataLoader(
            train_dataset, batch_size=4, shuffle=False,
            num_workers=0, pin_memory=True, collate_fn=dynamic_collate_fn
        )
    
    test_loader = None
    if test_dataset is not None and not test_df.empty:
        test_loader = DataLoader(
            test_dataset, batch_size=4, shuffle=False,
            num_workers=0, pin_memory=True, collate_fn=dynamic_collate_fn
        )
    else:
        print("测试集为空，将使用验证集进行测试")
        test_loader = val_loader
    
    return train_loader, val_loader, test_loader, train_df, val_df, test_df, surgery_weights, prognosis_weights

def plot_roc_pr_confusion_matrices(surgery_labels, surgery_preds, surgery_probs, 
                                  prognosis_labels, prognosis_preds, prognosis_probs,
                                  model_name="Model"):
    """绘制ROC曲线、PR曲线和混淆矩阵"""
    # 创建子图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 手术决策 - ROC曲线
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(surgery_labels, surgery_probs)
    roc_auc = auc(fpr, tpr)
    
    axes[0, 0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC曲线 (AUC = {roc_auc:.2f})')
    axes[0, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机分类器')
    axes[0, 0].set_xlim([0.0, 1.0])
    axes[0, 0].set_ylim([0.0, 1.05])
    axes[0, 0].set_xlabel('假阳性率')
    axes[0, 0].set_ylabel('真阳性率')
    axes[0, 0].set_title(f'{model_name} - 手术决策ROC曲线')
    axes[0, 0].legend(loc="lower right")
    axes[0, 0].grid(True, alpha=0.3)
    
    # 手术决策 - PR曲线
    precision, recall, _ = precision_recall_curve(surgery_labels, surgery_probs)
    avg_precision = average_precision_score(surgery_labels, surgery_probs)
    
    axes[0, 1].plot(recall, precision, color='blue', lw=2, label=f'PR曲线 (AP = {avg_precision:.2f})')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('召回率')
    axes[0, 1].set_ylabel('精确率')
    axes[0, 1].set_title(f'{model_name} - 手术决策PR曲线')
    axes[0, 1].legend(loc="lower left")
    axes[0, 1].grid(True, alpha=0.3)
    
    # 手术决策 - 混淆矩阵
    cm_surgery = confusion_matrix(surgery_labels, surgery_preds)
    sns.heatmap(cm_surgery, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['不需要', '需要'], yticklabels=['不需要', '需要'], ax=axes[0, 2])
    axes[0, 2].set_title(f'{model_name} - 手术决策混淆矩阵')
    axes[0, 2].set_xlabel('预测')
    axes[0, 2].set_ylabel('真实')
    
    # 预后 - ROC曲线
    # 过滤出需要手术的患者
    mask = [1 if label == 1 else 0 for label in surgery_labels]
    prognosis_labels_filtered = [l for l, m in zip(prognosis_labels, mask) if m == 1]
    prognosis_preds_filtered = [p for p, m in zip(prognosis_preds, mask) if m == 1]
    prognosis_probs_filtered = [p for p, m in zip(prognosis_probs, mask) if m == 1]
    
    if len(set(prognosis_labels_filtered)) > 1 and len(prognosis_labels_filtered) > 0:
        fpr2, tpr2, _ = roc_curve(prognosis_labels_filtered, prognosis_probs_filtered)
        roc_auc2 = auc(fpr2, tpr2)
        
        axes[1, 0].plot(fpr2, tpr2, color='green', lw=2, label=f'ROC曲线 (AUC = {roc_auc2:.2f})')
        axes[1, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机分类器')
        axes[1, 0].set_xlim([0.0, 1.0])
        axes[1, 0].set_ylim([0.0, 1.05])
        axes[1, 0].set_xlabel('假阳性率')
        axes[1, 0].set_ylabel('真阳性率')
        axes[1, 0].set_title(f'{model_name} - 预后ROC曲线 (仅限需要手术患者)')
        axes[1, 0].legend(loc="lower right")
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, '无足够数据绘制\nROC曲线', horizontalalignment='center', 
                        verticalalignment='center', transform=axes[1, 0].transAxes, fontsize=14)
        axes[1, 0].set_title(f'{model_name} - 预后ROC曲线 (数据不足)')
    
    # 预后 - PR曲线
    if len(set(prognosis_labels_filtered)) > 1 and len(prognosis_labels_filtered) > 0:
        precision2, recall2, _ = precision_recall_curve(prognosis_labels_filtered, prognosis_probs_filtered)
        avg_precision2 = average_precision_score(prognosis_labels_filtered, prognosis_probs_filtered)
        
        axes[1, 1].plot(recall2, precision2, color='red', lw=2, label=f'PR曲线 (AP = {avg_precision2:.2f})')
        axes[1, 1].set_xlim([0.0, 1.0])
        axes[1, 1].set_ylim([0.0, 1.05])
        axes[1, 1].set_xlabel('召回率')
        axes[1, 1].set_ylabel('精确率')
        axes[1, 1].set_title(f'{model_name} - 预后PR曲线 (仅限需要手术患者)')
        axes[1, 1].legend(loc="lower left")
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, '无足够数据绘制\nPR曲线', horizontalalignment='center', 
                        verticalalignment='center', transform=axes[1, 1].transAxes, fontsize=14)
        axes[1, 1].set_title(f'{model_name} - 预后PR曲线 (数据不足)')
    
    # 预后 - 混淆矩阵
    if len(prognosis_labels_filtered) > 0:
        cm_prognosis = confusion_matrix(prognosis_labels_filtered, prognosis_preds_filtered)
        sns.heatmap(cm_prognosis, annot=True, fmt='d', cmap='Reds',
                    xticklabels=['一次', '二次'], yticklabels=['一次', '二次'], ax=axes[1, 2])
        axes[1, 2].set_title(f'{model_name} - 预后混淆矩阵 (仅限需要手术患者)')
        axes[1, 2].set_xlabel('预测')
        axes[1, 2].set_ylabel('真实')
    else:
        axes[1, 2].text(0.5, 0.5, '无需要手术\n患者的预后数据', horizontalalignment='center', 
                        verticalalignment='center', transform=axes[1, 2].transAxes, fontsize=14)
        axes[1, 2].set_title(f'{model_name} - 预后混淆矩阵 (数据不足)')
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_evaluation_metrics.png', dpi=150, bbox_inches='tight')
    plt.show()

def generate_detailed_report(result, test_df, model_name="Best Model"):
    """生成详细评估报告"""
    (_, surgery_acc, prognosis_acc, surgery_f1, prognosis_f1,
     surgery_preds, surgery_labels, surgery_probs,
     prognosis_preds, prognosis_labels, prognosis_probs) = result
    
    print("\n=== 手术决策评估 ===")
    print(classification_report(surgery_labels, surgery_preds, 
                               target_names=['不需要治疗', '需要治疗'],
                               digits=4))
    print(f"AUC Score: {roc_auc_score(surgery_labels, surgery_probs):.4f}")
    
    print("\n=== 手术预后评估 (仅限需要治疗病例) ===")
    mask = [1 if label == 1 else 0 for label in surgery_labels]
    prognosis_preds_filtered = [p for p, m in zip(prognosis_preds, mask) if m == 1]
    prognosis_labels_filtered = [l for l, m in zip(prognosis_labels, mask) if m == 1]
    prognosis_probs_filtered = [p for p, m in zip(prognosis_probs, mask) if m == 1]
    
    if prognosis_labels_filtered:
        print(classification_report(prognosis_labels_filtered, prognosis_preds_filtered,
                                   target_names=['一次手术', '二次手术'],
                                   digits=4))
        if len(set(prognosis_labels_filtered)) > 1:  # 确保有两个类别
            print(f"AUC Score: {roc_auc_score(prognosis_labels_filtered, prognosis_probs_filtered):.4f}")
        
        # 绘制评估图
        plot_roc_pr_confusion_matrices(surgery_labels, surgery_preds, surgery_probs,
                                      prognosis_labels, prognosis_preds, prognosis_probs,
                                      model_name)
    else:
        print("没有需要治疗的测试病例")

def visualize_results(results):
    """可视化所有模型结果"""
    model_names = list(results.keys())
    
    # 提取指标
    val_surgery_accs = [results[name]['val_surgery_acc'] for name in model_names]
    val_prognosis_accs = [results[name]['val_prognosis_acc'] for name in model_names]
    val_surgery_f1s = [results[name]['val_surgery_f1'] for name in model_names]
    val_prognosis_f1s = [results[name]['val_prognosis_f1'] for name in model_names]
    
    test_surgery_accs = [results[name]['test_surgery_acc'] for name in model_names]
    test_prognosis_accs = [results[name]['test_prognosis_acc'] for name in model_names]
    test_surgery_f1s = [results[name]['test_surgery_f1'] for name in model_names]
    test_prognosis_f1s = [results[name]['test_prognosis_f1'] for name in model_names]
    
    x = np.arange(len(model_names))
    width = 0.15
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 验证集准确率
    axes[0, 0].bar(x - width*1.5, val_surgery_accs, width, label='手术决策', color='skyblue')
    axes[0, 0].bar(x - width*0.5, val_prognosis_accs, width, label='手术预后', color='lightcoral')
    axes[0, 0].bar(x + width*0.5, val_surgery_f1s, width, label='手术F1', color='lightgreen')
    axes[0, 0].bar(x + width*1.5, val_prognosis_f1s, width, label='预后F1', color='gold')
    axes[0, 0].set_xlabel('模型')
    axes[0, 0].set_ylabel('分数')
    axes[0, 0].set_title('验证集性能比较')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 测试集准确率
    axes[0, 1].bar(x - width*1.5, test_surgery_accs, width, label='手术决策', color='skyblue')
    axes[0, 1].bar(x - width*0.5, test_prognosis_accs, width, label='手术预后', color='lightcoral')
    axes[0, 1].bar(x + width*0.5, test_surgery_f1s, width, label='手术F1', color='lightgreen')
    axes[0, 1].bar(x + width*1.5, test_prognosis_f1s, width, label='预后F1', color='gold')
    axes[0, 1].set_xlabel('模型')
    axes[0, 1].set_ylabel('分数')
    axes[0, 1].set_title('测试集性能比较')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(model_names, rotation=45, ha='right')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 综合得分比较
    val_combined = [(a+b+c+d)/4 for a, b, c, d in zip(val_surgery_accs, val_prognosis_accs, 
                                                      val_surgery_f1s, val_prognosis_f1s)]
    test_combined = [(a+b+c+d)/4 for a, b, c, d in zip(test_surgery_accs, test_prognosis_accs, 
                                                       test_surgery_f1s, test_prognosis_f1s)]
    
    axes[1, 0].bar(x - width/2, val_combined, width, label='验证集综合得分', color='steelblue')
    axes[1, 0].bar(x + width/2, test_combined, width, label='测试集综合得分', color='coral')
    axes[1, 0].set_xlabel('模型')
    axes[1, 0].set_ylabel('综合得分')
    axes[1, 0].set_title('模型综合性能比较')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(model_names, rotation=45, ha='right')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 损失曲线对比
    for model_name in model_names:
        axes[1, 1].plot(results[model_name]['history']['val_loss'], label=model_name)
    
    axes[1, 1].set_xlabel('轮次')
    axes[1, 1].set_ylabel('验证损失')
    axes[1, 1].set_title('验证损失曲线对比')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 创建性能汇总表格
    summary_df = pd.DataFrame({
        '模型': model_names,
        '验证_手术准确率': [f'{v:.4f}' for v in val_surgery_accs],
        '验证_预后准确率': [f'{v:.4f}' for v in val_prognosis_accs],
        '验证_手术F1': [f'{v:.4f}' for v in val_surgery_f1s],
        '验证_预后F1': [f'{v:.4f}' for v in val_prognosis_f1s],
        '测试_手术准确率': [f'{v:.4f}' for v in test_surgery_accs],
        '测试_预后准确率': [f'{v:.4f}' for v in test_prognosis_accs],
        '测试_手术F1': [f'{v:.4f}' for v in test_surgery_f1s],
        '测试_预后F1': [f'{v:.4f}' for v in test_prognosis_f1s],
    })
    
    print("\n=== 模型性能汇总 ===")
    print(summary_df.to_string(index=False))

# ==================== 主程序 ====================

if __name__ == "__main__":
    # 检查数据路径
    DATA_PATH = 'd:/rop/data'
    if not os.path.exists(DATA_PATH):
        print("请确认数据路径是否正确！")
        print("预期路径: d:/rop/data/")
        print("请在该路径下放置'目录.xlsx'文件和'图片'文件夹")
    else:
        # 准备数据
        data_result = prepare_data()
        if data_result[0] is not None:  # 检查是否成功准备数据
            train_loader, val_loader, test_loader, train_df, val_df, test_df, surgery_weights, prognosis_weights = data_result
            
            # 训练四种模型
            print("\n7. 训练四种多模态模型...")
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f'Using device: {device}')
            
            # 初始化模型管理器
            model_manager = ModelManager()
            
            # 模型映射字典
            model_classes = {
                'Transformer_Fusion': MultiModalModel3,
                'TwoTower': MultiModalModel4,
                'EarlyFusion_Attention': MultiModalModel1,
                'LateFusion_LSTM': MultiModalModel2
            }
            
            results = {}
            
            # 询问用户是否要加载已保存的模型
            print("\n检查已保存的模型...")
            saved_models = model_manager.list_saved_models()
            if saved_models:
                print(f"找到已保存的模型: {saved_models}")
                load_choice = input("是否加载已保存的模型？(y/n, 默认n): ").strip().lower()
            else:
                load_choice = 'n'
            
            for model_name, model_class in model_classes.items():
                print(f"\n{'='*60}")
                print(f"处理模型: {model_name}")
                print('='*60)
                
                # 检查是否加载已保存的模型
                if load_choice == 'y' and model_name in saved_models:
                    print(f"尝试加载已保存的模型: {model_name}")
                    model, history, saved_result = model_manager.load_model(model_name, model_class, device)
                    
                    if model is not None and saved_result is not None:
                        # 使用保存的结果
                        results[model_name] = saved_result
                        print(f"已加载模型 {model_name} 的保存结果")
                        
                        # 检查是否需要重新评估
                        re_evaluate = input(f"是否重新评估模型 {model_name}？(y/n, 默认n): ").strip().lower()
                        if re_evaluate == 'y':
                            print(f"重新评估模型 {model_name}...")
                            # 重新评估
                            criterion_surgery = nn.CrossEntropyLoss(weight=torch.FloatTensor(surgery_weights).to(device))
                            criterion_prognosis = nn.CrossEntropyLoss(weight=torch.FloatTensor(prognosis_weights).to(device))
                            
                            # 在验证集上评估
                            (val_loss, val_surgery_acc, val_prognosis_acc, val_surgery_f1, val_prognosis_f1,
                             _, _, _, _, _, _) = evaluate(
                                model, val_loader, criterion_surgery, criterion_prognosis, device
                            )
                            
                            # 在测试集上评估
                            (test_loss, test_surgery_acc, test_prognosis_acc, test_surgery_f1, test_prognosis_f1,
                             test_surgery_preds, test_surgery_labels, test_surgery_probs,
                             test_prognosis_preds, test_prognosis_labels, test_prognosis_probs) = evaluate(
                                model, test_loader, criterion_surgery, criterion_prognosis, device
                            )
                            
                            # 更新结果
                            results[model_name].update({
                                'val_surgery_acc': val_surgery_acc,
                                'val_prognosis_acc': val_prognosis_acc,
                                'val_surgery_f1': val_surgery_f1,
                                'val_prognosis_f1': val_prognosis_f1,
                                'test_surgery_acc': test_surgery_acc,
                                'test_prognosis_acc': test_prognosis_acc,
                                'test_surgery_f1': test_surgery_f1,
                                'test_prognosis_f1': test_prognosis_f1,
                                'test_results': (test_loss, test_surgery_acc, test_prognosis_acc, test_surgery_f1, test_prognosis_f1,
                                               test_surgery_preds, test_surgery_labels, test_surgery_probs,
                                               test_prognosis_preds, test_prognosis_labels, test_prognosis_probs),
                            })
                        
                        continue  # 跳过训练
                
                # 训练新模型
                print(f"训练新模型: {model_name}")
                model = model_class().to(device)
                
                # 定义损失函数（带类别权重）
                surgery_weight = torch.FloatTensor(surgery_weights).to(device)
                prognosis_weight = torch.FloatTensor(prognosis_weights).to(device)
                
                criterion_surgery = nn.CrossEntropyLoss(weight=surgery_weight)
                criterion_prognosis = nn.CrossEntropyLoss(weight=prognosis_weight)
                
                # 优化器
                optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)  # 调整为20个epoch
                
                # 训练历史记录
                history = {
                    'train_loss': [], 'train_surgery_acc': [], 'train_prognosis_acc': [],
                    'train_surgery_f1': [], 'train_prognosis_f1': [],
                    'val_loss': [], 'val_surgery_acc': [], 'val_prognosis_acc': [],
                    'val_surgery_f1': [], 'val_prognosis_f1': []
                }
                
                best_val_acc = 0
                best_model_path = f'best_{model_name}.pth'
                patience = 5  # 早停参数
                patience_counter = 0  # 早停计数器
                
                # 训练循环 - 调整为20个epoch
                EPOCHS = 20
                for epoch in range(EPOCHS):
                    # 训练
                    train_loss, train_surgery_acc, train_prognosis_acc = train_epoch(
                        model, train_loader, criterion_surgery, criterion_prognosis,
                        optimizer, device, epoch, EPOCHS
                    )
                    
                    # 验证（使用验证集）
                    (val_loss, val_surgery_acc, val_prognosis_acc, val_surgery_f1, val_prognosis_f1,
                     _, _, _, _, _, _) = evaluate(
                        model, val_loader, criterion_surgery, criterion_prognosis, device
                    )
                    
                    # 更新学习率
                    scheduler.step()
                    
                    # 记录历史
                    history['train_loss'].append(train_loss)
                    history['train_surgery_acc'].append(train_surgery_acc)
                    history['train_prognosis_acc'].append(train_prognosis_acc)
                    history['train_surgery_f1'].append(train_surgery_acc)  # 简化，训练时不计算F1
                    history['train_prognosis_f1'].append(train_prognosis_acc)
                    
                    history['val_loss'].append(val_loss)
                    history['val_surgery_acc'].append(val_surgery_acc)
                    history['val_prognosis_acc'].append(val_prognosis_acc)
                    history['val_surgery_f1'].append(val_surgery_f1)
                    history['val_prognosis_f1'].append(val_prognosis_f1)
                    
                    # 保存最佳模型
                    current_val_acc = (val_surgery_acc + val_prognosis_acc + val_surgery_f1 + val_prognosis_f1) / 4
                    if current_val_acc > best_val_acc:
                        best_val_acc = current_val_acc
                        torch.save(model.state_dict(), best_model_path)
                        print(f"保存最佳模型，验证综合得分: {current_val_acc:.4f}")
                        patience_counter = 0  # 重置早停计数器
                    else:
                        patience_counter += 1
                    
                    # 早停检查
                    if patience_counter >= patience:
                        print(f"早停触发，第{epoch+1}轮停止训练")
                        break
                    
                    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                          f"Val Surgery Acc: {val_surgery_acc:.4f} | Val Prognosis Acc: {val_prognosis_acc:.4f} | "
                          f"Patience Counter: {patience_counter}/{patience}")
                
                # 加载最佳模型进行最终测试评估
                model.load_state_dict(torch.load(best_model_path))
                
                # 在验证集上最终评估
                (val_loss, val_surgery_acc, val_prognosis_acc, val_surgery_f1, val_prognosis_f1,
                 _, _, _, _, _, _) = evaluate(model, val_loader, criterion_surgery, 
                                            criterion_prognosis, device)
                
                # 在测试集上评估
                (test_loss, test_surgery_acc, test_prognosis_acc, test_surgery_f1, test_prognosis_f1,
                 test_surgery_preds, test_surgery_labels, test_surgery_probs,
                 test_prognosis_preds, test_prognosis_labels, test_prognosis_probs) = evaluate(
                    model, test_loader, criterion_surgery, criterion_prognosis, device
                )
                
                # 保存结果
                result = {
                    'history': history,
                    'val_surgery_acc': val_surgery_acc,
                    'val_prognosis_acc': val_prognosis_acc,
                    'val_surgery_f1': val_surgery_f1,
                    'val_prognosis_f1': val_prognosis_f1,
                    'test_surgery_acc': test_surgery_acc,
                    'test_prognosis_acc': test_prognosis_acc,
                    'test_surgery_f1': test_surgery_f1,
                    'test_prognosis_f1': test_prognosis_f1,
                    'test_results': (test_loss, test_surgery_acc, test_prognosis_acc, test_surgery_f1, test_prognosis_f1,
                                   test_surgery_preds, test_surgery_labels, test_surgery_probs,
                                   test_prognosis_preds, test_prognosis_labels, test_prognosis_probs),
                    'model': model
                }
                
                # 保存到模型管理器
                metadata = {
                    'model_name': model_name,
                    'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'num_epochs_trained': len(history['train_loss']),
                    'best_val_acc': best_val_acc,
                    'device': str(device)
                }
                model_manager.save_model(model_name, model, history, result, metadata)
                
                results[model_name] = result
                
                # 绘制评估图
                plot_roc_pr_confusion_matrices(test_surgery_labels, test_surgery_preds, test_surgery_probs,
                                              test_prognosis_labels, test_prognosis_preds, test_prognosis_probs,
                                              model_name)
            
            # 选择最佳模型
            print("\n8. 选择最佳模型...")
            
            best_model_name = None
            best_score = 0
            
            for model_name, result in results.items():
                val_score = (result['val_surgery_acc'] + result['val_prognosis_acc'] + 
                            result['val_surgery_f1'] + result['val_prognosis_f1']) / 4
                test_score = (result['test_surgery_acc'] + result['test_prognosis_acc'] + 
                             result['test_surgery_f1'] + result['test_prognosis_f1']) / 4
                
                print(f"{model_name}:")
                print(f"  验证集 - 手术准确率={result['val_surgery_acc']:.4f}, 预后准确率={result['val_prognosis_acc']:.4f}")
                print(f"          手术F1={result['val_surgery_f1']:.4f}, 预后F1={result['val_prognosis_f1']:.4f}, 综合得分={val_score:.4f}")
                print(f"  测试集 - 手术准确率={result['test_surgery_acc']:.4f}, 预后准确率={result['test_prognosis_acc']:.4f}")
                print(f"          手术F1={result['test_surgery_f1']:.4f}, 预后F1={result['test_prognosis_f1']:.4f}, 综合得分={test_score:.4f}")
                
                if test_score > best_score:
                    best_score = test_score
                    best_model_name = model_name
            
            print(f"\n最佳模型: {best_model_name} (测试集综合得分: {best_score:.4f})")
            
            # 生成详细报告
            print("\n9. 生成详细评估报告...")
            
            best_result = results[best_model_name]
            generate_detailed_report(best_result['test_results'], test_df, best_model_name)
            
            # 可视化结果
            visualize_results(results)
            
            print(f"\n项目完成！最佳模型是: {best_model_name}")
            print(f"最佳模型已保存为: best_{best_model_name}.pth")
            print(f"所有模型结果已保存到 saved_models/ 目录")
        else:
            print("数据准备失败，无法继续训练")