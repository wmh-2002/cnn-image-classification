"""
模型评估模块
包含模型评估、预测和可视化功能
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import os


def evaluate_model(model, test_loader, classes, device='cpu'):
    """
    在测试集上评估模型
    :param model: 已训练的模型
    :param test_loader: 测试数据加载器
    :param classes: 类别列表
    :param device: 设备 ('cpu' 或 'cuda')
    :return: 准确率、真实标签、预测标签
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        progress_bar = tqdm(test_loader, desc="评估模型")
        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100 * sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    
    print(f"测试准确率: {accuracy:.2f}%")
    
    return accuracy, all_labels, all_preds


def plot_confusion_matrix(y_true, y_pred, classes, title="混淆矩阵"):
    """
    绘制混淆矩阵
    :param y_true: 真实标签
    :param y_pred: 预测标签
    :param classes: 类别列表
    :param title: 图表标题
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=classes,
        yticklabels=classes
    )
    plt.title(title)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('./confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()


def classification_report_analysis(y_true, y_pred, classes):
    """
    生成分类报告详细分析
    :param y_true: 真实标签
    :param y_pred: 预测标签
    :param classes: 类别列表
    :return: 分类报告字符串
    """
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    
    print("\n=== 详细分类报告 ===")
    print(classification_report(y_true, y_pred, target_names=classes))
    
    return report


def predict_single_image(model, image_tensor, classes, device='cpu'):
    """
    对单张图像进行预测
    :param model: 模型
    :param image_tensor: 图像张量
    :param classes: 类别列表
    :param device: 设备
    :return: 预测类别和置信度
    """
    model.eval()
    
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(device)  # 添加批次维度
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = classes[predicted.item()]
        confidence_score = confidence.item()
    
    return predicted_class, confidence_score


def visualize_predictions(model, test_loader, classes, device='cpu', num_images=8):
    """
    可视化预测结果
    :param model: 模型
    :param test_loader: 测试数据加载器
    :param classes: 类别列表
    :param device: 设备
    :param num_images: 显示的图像数量
    """
    model.eval()
    
    # 获取一批数据
    inputs, labels = next(iter(test_loader))
    inputs, labels = inputs.to(device), labels.to(device)
    
    with torch.no_grad():
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
    
    # 转换回CPU以便可视化
    inputs = inputs.cpu()
    labels = labels.cpu()
    preds = preds.cpu()
    
    # 创建图形
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    
    for i in range(min(num_images, len(inputs))):
        # 反归一化图像（仅适用于ImageNet归一化）
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        img = inputs[i] * std.view(3, 1, 1) + mean.view(3, 1, 1)
        img = torch.clamp(img, 0, 1)
        
        axes[i].imshow(np.transpose(img.numpy(), (1, 2, 0)))
        axes[i].set_title(f'真实: {classes[labels[i]]}\n预测: {classes[preds[i]]}')
        axes[i].axis('off')
    
    for i in range(min(num_images, len(inputs)), num_images):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('./prediction_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()


def model_performance_summary(model, train_loader, val_loader, test_loader, classes, device='cpu'):
    """
    模型性能总结
    :param model: 模型
    :param train_loader: 训练加载器
    :param val_loader: 验证加载器
    :param test_loader: 测试加载器
    :param classes: 类别列表
    :param device: 设备
    :return: 包含所有评估结果的字典
    """
    print("=" * 60)
    print("模型性能综合评估")
    print("=" * 60)
    
    # 在测试集上评估
    test_accuracy, y_true, y_pred = evaluate_model(model, test_loader, classes, device)
    
    # 生成分类报告
    report = classification_report_analysis(y_true, y_pred, classes)
    
    # 绘制混淆矩阵
    plot_confusion_matrix(y_true, y_pred, classes)
    
    # 可视化预测结果
    visualize_predictions(model, test_loader, classes, device)
    
    # 计算每个类别的准确率
    class_correct = [0 for _ in range(len(classes))]
    class_total = [0 for _ in range(len(classes))]
    
    for i in range(len(y_true)):
        label = y_true[i]
        pred = y_pred[i]
        if label == pred:
            class_correct[label] += 1
        class_total[label] += 1
    
    print("\n=== 各类别准确率 ===")
    for i in range(len(classes)):
        if class_total[i] > 0:
            class_acc = 100 * class_correct[i] / class_total[i]
            print(f'{classes[i]}: {class_acc:.2f}% ({class_correct[i]}/{class_total[i]})')
        else:
            print(f'{classes[i]}: 无测试样本')
    
    # 总结信息
    summary = {
        'test_accuracy': test_accuracy,
        'classification_report': report,
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'per_class_accuracy': {classes[i]: 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0 
                              for i in range(len(classes))}
    }
    
    print(f"\n总体测试准确率: {test_accuracy:.2f}%")
    
    return summary