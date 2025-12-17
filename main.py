"""
主程序入口
整合整个垃圾分类CNN模型训练和评估流程
"""
import torch
import os
import sys
from datetime import datetime

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import create_dataloaders
from model.cnn_model import get_model
from model.model_train import train_model, plot_training_history
from model.model_eval import model_performance_summary
from src.utils import get_device, set_seed, create_experiment_dir, save_results


def main():
    """
    主函数：执行完整的垃圾分类模型训练和评估流程
    """
    print("=" * 70)
    print("基于卷积神经网络的垃圾分类系统 - 训练与评估")
    print("=" * 70)
    
    # 设置随机种子以确保结果可重现
    set_seed(42)
    
    # 使用CPU设备
    device = get_device(use_gpu=True)  # 强制使用CPU
    
    # 设置数据目录和超参数
    data_dir = './dataset_split'  # 数据集目录
    model_name = 'advanced_cnn'  # 可选 'simple_cnn' 或 'advanced_cnn'
    num_epochs = 10  # 训练轮数，可根据需要调整
    batch_size = 32  # 批次大小
    learning_rate = 0.001  # 学习率
    num_classes = 8  # 垃圾类别数（根据实际数据集调整）
    
    # 检查数据目录是否存在
    if not os.path.exists(data_dir):
        print(f"错误: 数据目录 '{data_dir}' 不存在!")
        print("请确保数据集已按以下结构组织:")
        print(f"{data_dir}/")
        print("  ├── train/")
        print("  ├── val/")
        print("  └── test/")
        return
    
    print(f"数据目录: {data_dir}")
    print(f"模型类型: {model_name}")
    print(f"训练轮数: {num_epochs}")
    print(f"批次大小: {batch_size}")
    print(f"学习率: {learning_rate}")
    print(f"设备: {device}")
    print("-" * 70)
    
    try:
        # 1. 创建数据加载器
        print("正在加载和预处理数据...")
        train_loader, val_loader, test_loader, classes = create_dataloaders(
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=0  # CPU模式下使用0个工作进程
        )
        
        print(f"发现类别: {classes}")
        print(f"训练样本数: {len(train_loader.dataset)}")
        print(f"验证样本数: {len(val_loader.dataset)}")
        print(f"测试样本数: {len(test_loader.dataset)}")
        
        # 更新类别数
        num_classes = len(classes)
        print(f"实际类别数: {num_classes}")
        
        # 2. 初始化模型
        print(f"\n正在初始化 {model_name} 模型...")
        model = get_model(
            model_name=model_name,
            num_classes=num_classes,
            dropout_rate=0.3
        )
        
        # 计算参数数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"模型参数总数: {total_params:,}")
        print(f"可训练参数数: {trainable_params:,}")
        
        # 3. 创建实验目录
        experiment_dir = create_experiment_dir(
            base_dir='./experiments',
            experiment_name=f'garbage_classifier_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        )
        
        # 4. 训练模型
        print(f"\n开始训练模型...")
        history, trained_model = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            device=device,
            save_path=os.path.join(experiment_dir, 'checkpoints')
        )
        
        # 5. 绘制训练历史
        print(f"\n绘制训练历史图表...")
        try:
            plot_training_history(history)
            print("训练历史图表已保存为 './training_history.png'")
        except Exception as e:
            print(f"绘制训练历史时出错: {e}")
        
        # 6. 在测试集上评估模型
        print(f"\n在测试集上评估模型...")
        eval_results = model_performance_summary(
            model=trained_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            classes=classes,
            device=device
        )
        
        # 7. 保存最终结果
        results = {
            'experiment_info': {
                'model_name': model_name,
                'num_epochs': num_epochs,
                'batch_size': batch_size,
                'learning_rate': learning_rate,
                'device': str(device),
                'timestamp': datetime.now().isoformat(),
                'classes': classes
            },
            'training_history': {
                'train_loss': history['train_loss'],
                'train_acc': history['train_acc'],
                'val_loss': history['val_loss'],
                'val_acc': history['val_acc'],
                'learning_rate_schedule': history['lr']
            },
            'evaluation_results': {
                'test_accuracy': eval_results['test_accuracy'],
                'classification_report': eval_results['classification_report'],
                'per_class_accuracy': eval_results['per_class_accuracy']
            }
        }
        
        results_path = os.path.join(experiment_dir, 'results', 'final_results.json')
        save_results(results, results_path)
        
        print(f"\n训练和评估完成!")
        print(f"实验结果保存在: {experiment_dir}")
        print(f"最终结果保存在: {results_path}")
        print(f"测试准确率: {eval_results['test_accuracy']:.2f}%")
        
    except Exception as e:
        print(f"训练过程中出现错误: {str(e)}")
        print("请检查数据集路径和格式是否正确")
        import traceback
        traceback.print_exc()


def predict_single_image_demo():
    """
    演示对单张图像进行预测的功能
    """
    import torchvision.transforms as transforms
    from PIL import Image
    from model.model_eval import predict_single_image
    
    # 示例：如何对单张图像进行预测
    print("\n" + "=" * 70)
    print("单张图像预测演示")
    print("=" * 70)
    
    # 注意：这只是一个示例代码结构，实际情况需要加载已训练的模型
    print("要使用单张图像预测功能，请先训练好模型，然后参考以下代码:")
    print("""
    # 加载已训练的模型
    model = get_model(model_name='advanced_cnn', num_classes=num_classes)
    device = get_device(use_gpu=False)
    
    # 加载模型权重
    checkpoint = torch.load('path/to/your/trained/model.pth', map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    # 加载和预处理单张图像
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open('path/to/your/image.jpg').convert('RGB')
    image_tensor = transform(image)
    
    # 进行预测
    classes = [...] # 你的类别列表
    predicted_class, confidence = predict_single_image(model, image_tensor, classes, device)
    print(f'预测类别: {predicted_class}, 置信度: {confidence:.4f}')
    """)


if __name__ == "__main__":
    main()
    predict_single_image_demo()