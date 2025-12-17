"""
辅助函数模块
包含模型保存、加载和其他实用函数
"""
import torch
import os
import json
import numpy as np
from datetime import datetime


def save_model(model, model_path, optimizer=None, epoch=None, loss=None, **kwargs):
    """
    保存模型
    :param model: 模型
    :param model_path: 模型保存路径
    :param optimizer: 优化器（可选）
    :param epoch: 当前训练轮数（可选）
    :param loss: 当前损失值（可选）
    :param kwargs: 其他要保存的信息
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'timestamp': datetime.now().isoformat()
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    
    if loss is not None:
        checkpoint['loss'] = loss
    
    # 添加其他参数
    for key, value in kwargs.items():
        checkpoint[key] = value
    
    torch.save(checkpoint, model_path)
    print(f"模型已保存到: {model_path}")


def load_model(model, model_path, optimizer=None, map_location='cpu'):
    """
    加载模型
    :param model: 模型
    :param model_path: 模型路径
    :param optimizer: 优化器（可选）
    :param map_location: 设备映射
    :return: epoch, loss (如果存在)
    """
    checkpoint = torch.load(model_path, map_location=map_location)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint.get('epoch', None)
    loss = checkpoint.get('loss', None)
    
    print(f"模型已从 {model_path} 加载")
    
    return epoch, loss


def count_parameters(model):
    """
    计算模型参数数量
    :param model: 模型
    :return: 总参数数和可训练参数数
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数数: {total_params:,}")
    print(f"可训练参数数: {trainable_params:,}")
    
    return total_params, trainable_params


def get_device(use_gpu=True):
    """
    获取设备
    :param use_gpu: 是否尝试使用GPU
    :return: 设备对象
    """
    if use_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("使用 CPU 进行训练和推理")
    
    return device


def set_seed(seed=42):
    """
    设置随机种子以确保结果可重现
    :param seed: 随机种子
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"随机种子设置为: {seed}")


def create_experiment_dir(base_dir='./experiments', experiment_name=None):
    """
    创建实验目录
    :param base_dir: 基础目录
    :param experiment_name: 实验名称，如果为None则使用时间戳
    :return: 实验目录路径
    """
    if experiment_name is None:
        experiment_name = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    experiment_dir = os.path.join(base_dir, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    
    # 创建子目录
    os.makedirs(os.path.join(experiment_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(experiment_dir, 'results'), exist_ok=True)
    os.makedirs(os.path.join(experiment_dir, 'logs'), exist_ok=True)
    
    print(f"创建实验目录: {experiment_dir}")
    
    return experiment_dir


def save_results(results, save_path):
    """
    保存实验结果
    :param results: 结果字典
    :param save_path: 保存路径
    """
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    
    print(f"结果已保存到: {save_path}")


def load_results(load_path):
    """
    加载实验结果
    :param load_path: 加载路径
    :return: 结果字典
    """
    with open(load_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print(f"结果已从 {load_path} 加载")
    
    return results


def print_model_summary(model, input_size=(3, 224, 224)):
    """
    打印模型摘要
    :param model: 模型
    :param input_size: 输入尺寸
    """
    try:
        from torchsummary import summary
        summary(model, input_size)
    except ImportError:
        print("需要安装 torchsummary 包才能显示详细摘要: pip install torchsummary")
        total_params, trainable_params = count_parameters(model)
        print(f"输入尺寸: {input_size}")


def calculate_flops(model, input_size=(1, 3, 224, 224)):
    """
    计算模型FLOPs（粗略估算）
    :param model: 模型
    :param input_size: 输入尺寸
    :return: FLOPs 数量
    """
    try:
        from thop import profile
        input_tensor = torch.randn(input_size)
        flops, params = profile(model, inputs=(input_tensor,))
        print(f"FLOPs: {flops / 1e9:.2f}G")
        print(f"参数量: {params / 1e6:.2f}M")
        return flops, params
    except ImportError:
        print("需要安装 thop 包来计算 FLOPs: pip install thop")
        return None, None