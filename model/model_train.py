"""
模型训练模块
包含训练循环、验证循环等功能
"""
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime


def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    单个训练周期
    :param model: 模型
    :param dataloader: 训练数据加载器
    :param criterion: 损失函数
    :param optimizer: 优化器
    :param device: 设备 ('cpu' 或 'cuda')
    :return: 平均损失和准确率
    """
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    progress_bar = tqdm(dataloader, desc="训练中")
    for inputs, labels in progress_bar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 统计信息
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total_samples += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()
        
        # 更新进度条
        progress_bar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{100 * correct_predictions / total_samples:.2f}%'
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct_predictions / total_samples
    
    return epoch_loss, epoch_acc


def validate_epoch(model, dataloader, criterion, device):
    """
    单个验证周期
    :param model: 模型
    :param dataloader: 验证数据加载器
    :param criterion: 损失函数
    :param device: 设备 ('cpu' 或 'cuda')
    :return: 平均损失和准确率
    """
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="验证中")
        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            
            # 更新进度条
            progress_bar.set_postfix({
                'Val_Loss': f'{loss.item():.4f}',
                'Val_Acc': f'{100 * correct_predictions / total_samples:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct_predictions / total_samples
    
    return epoch_loss, epoch_acc


def train_model(model, train_loader, val_loader, num_epochs=20, learning_rate=0.001, 
                weight_decay=1e-4, device='cpu', save_path='./model/checkpoints/'):
    """
    完整的模型训练流程
    :param model: 待训练的模型
    :param train_loader: 训练数据加载器
    :param val_loader: 验证数据加载器
    :param num_epochs: 训练轮数
    :param learning_rate: 学习率
    :param weight_decay: 权重衰减系数
    :param device: 设备
    :param save_path: 模型保存路径
    :return: 训练历史记录
    """
    # 设置设备
    model.to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # 创建保存目录
    os.makedirs(save_path, exist_ok=True)
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': []
    }
    
    # 记录最佳验证准确率
    best_val_acc = 0.0
    best_model_state = None
    
    print(f"开始训练模型，总计 {num_epochs} 个epoch...")
    print(f"设备: {device}")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 30)
        
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 验证
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
        
        # 更新学习率
        scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        print(f"训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%")
        print(f"验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            best_model_path = os.path.join(save_path, f'best_model_epoch_{epoch+1}_acc_{val_acc:.2f}.pth')
            torch.save(model.state_dict(), best_model_path)
            print(f"保存最佳模型: {best_model_path}")
    
    # 保存最终模型
    final_model_path = os.path.join(save_path, f'final_model.pth')
    torch.save(model.state_dict(), final_model_path)
    print(f"保存最终模型: {final_model_path}")
    
    # 如果有最佳模型状态，则恢复它作为返回模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    print("\n训练完成！")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    
    return history, model


def plot_training_history(history):
    """
    绘制训练历史
    :param history: 训练历史字典
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 训练和验证损失
    axes[0, 0].plot(epochs, history['train_loss'], 'bo-', label='训练损失')
    axes[0, 0].plot(epochs, history['val_loss'], 'ro-', label='验证损失')
    axes[0, 0].set_title('模型损失')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('损失')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 训练和验证准确率
    axes[0, 1].plot(epochs, history['train_acc'], 'go-', label='训练准确率')
    axes[0, 1].plot(epochs, history['val_acc'], 'mo-', label='验证准确率')
    axes[0, 1].set_title('模型准确率')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('准确率 (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 学习率变化
    axes[1, 0].plot(epochs, history['lr'], 'co-')
    axes[1, 0].set_title('学习率变化')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('学习率')
    axes[1, 0].grid(True)
    
    # 准确率差异
    acc_diff = [train - val for train, val in zip(history['train_acc'], history['val_acc'])]
    axes[1, 1].plot(epochs, acc_diff, 'yo-')
    axes[1, 1].set_title('训练与验证准确率差异')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('准确率差异 (%)')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('./training_history.png', dpi=300, bbox_inches='tight')
    plt.show()