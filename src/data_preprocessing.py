"""
数据预处理模块
用于加载和预处理垃圾分类图像数据
"""
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
import pandas as pd
from pathlib import Path


def get_data_transforms(phase):
    """
    获取数据变换
    :param phase: 数据阶段 ('train', 'val', 'test')
    :return: 相应的数据变换
    """
    if phase == 'train':
        # 训练阶段的数据变换，包含数据增强
        transform = transforms.Compose([
            transforms.Resize((224, 224)),  # 调整图像大小
            transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
            transforms.RandomRotation(degrees=10),  # 随机旋转
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 颜色抖动
            transforms.ToTensor(),  # 转换为张量
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化
        ])
    else:
        # 验证和测试阶段的数据变换
        transform = transforms.Compose([
            transforms.Resize((224, 224)),  # 调整图像大小
            transforms.ToTensor(),  # 转换为张量
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化
        ])
    
    return transform


class GarbageDataset(Dataset):
    """
    垃圾分类数据集类
    """
    def __init__(self, root_dir, transform=None):
        """
        初始化数据集
        :param root_dir: 数据集根目录路径
        :param transform: 数据变换
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # 获取所有子文件夹（类别）
        self.classes = sorted([d.name for d in Path(root_dir).iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        # 构建图像路径和标签列表
        self.samples = []
        for class_name in self.classes:
            class_path = Path(root_dir) / class_name
            for img_path in class_path.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        
        # 应用数据变换
        if self.transform:
            image = self.transform(image)
        
        return image, label


def create_dataloaders(data_dir, batch_size=32, num_workers=0):
    """
    创建数据加载器
    :param data_dir: 数据目录包含 train, val, test 子目录
    :param batch_size: 批次大小
    :param num_workers: 工作进程数（使用CPU时设为0）
    :return: 训练、验证和测试数据加载器
    """
    # 获取数据变换
    train_transform = get_data_transforms('train')
    val_test_transform = get_data_transforms('val')
    
    # 创建数据集
    train_dataset = GarbageDataset(
        root_dir=os.path.join(data_dir, 'train'),
        transform=train_transform
    )
    
    val_dataset = GarbageDataset(
        root_dir=os.path.join(data_dir, 'val'),
        transform=val_test_transform
    )
    
    test_dataset = GarbageDataset(
        root_dir=os.path.join(data_dir, 'test'),
        transform=val_test_transform
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False  # CPU模式下不使用pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False  # CPU模式下不使用pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False  # CPU模式下不使用pin_memory
    )
    
    return train_loader, val_loader, test_loader, train_dataset.classes