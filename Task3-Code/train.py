import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
import sys
import ctypes
import pickle
from tqdm import tqdm

# dll_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64\cublas64_13.dll"
# ctypes.CDLL(dll_path)
# try:
#     import MyTensor as tt
#     import MyGo as go
# except ImportError as e:
#     print(f"Error importing custom modules: {e}")
#     print("Make sure go and tt are properly compiled")
#     sys.exit(1)

from autodiff.autograd import TensorNode
import autodiff.layer as layer
from autodiff.optimizer import SGDOptimizer, AdamWOptimizer
from autodiff.module import Module, Sequential, ResBlock

class ConvNet(Module):
    def __init__(self):
        super().__init__()
        self.net = Sequential(
            # 第一层卷积: 3输入通道 -> 16输出通道, 3x3卷积核, stride=1, padding=1
            layer.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            layer.ReLU(),
            layer.MaxPool2d(kernel_size=2, stride=2),
            
            # 第二层卷积: 16输入通道 -> 32输出通道, 3x3卷积核, stride=1, padding=1
            layer.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            layer.ReLU(),
            layer.MaxPool2d(kernel_size=2, stride=2),

            # 第三层卷积: 32输入通道 -> 32输出通道, 3x3卷积核, stride=1, padding=1
            layer.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1),
            layer.ReLU(),
            layer.MaxPool2d(kernel_size=2, stride=2),
            
            layer.Flatten(),
            
            # 全连接层: 32*4*4 -> 32*4*4
            layer.Linear(in_features=32*4*4, out_features=32*4*4),
            layer.BatchNorm1d(num_features=32*4*4),
            layer.ReLU(),

            # 全连接层: 32*4*4 -> 32*2*2
            layer.Linear(in_features=32*4*4, out_features=32*2*2),
            layer.BatchNorm1d(num_features=32*2*2),
            layer.ReLU(),

            # 输出层: 32*2*2 -> 10
            layer.Linear(in_features=32*2*2, out_features=10)
        )
    
    def forward(self, x):
        return self.net(x)

class ResNet(Module):
    def __init__(self, num_classes: int = 10, device: str = "gpu"):
        super().__init__()
        self.net = Sequential(
            # 初始卷积层
            layer.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            layer.BatchNorm2d(16),
            layer.ReLU(),
            
            # 第一个残差块：输入输出通道相同，无下采样
            ResBlock(in_channels=16, out_channels=16, stride=1),
            
            # 第二个残差块：通道数翻倍，下采样
            ResBlock(in_channels=16, out_channels=32, stride=2),
            
            # 第三个残差块：输入输出通道相同，无下采样
            ResBlock(in_channels=32, out_channels=32, stride=1),
            
            # 全局平均池化
            layer.GlobalAvgPool2d(),
            
            # 全连接层
            layer.Linear(in_features=32, out_features=num_classes),
        )
    
    def forward(self, x):
        return self.net(x)

# 计算准确率
def compute_accuracy(output, labels):
    """转移到 CPU 上计算，反正最后都得转到 CPU 打印出来"""
    output_np = output.numpy()
    pred = np.argmax(output_np, axis=1)
    labels_np = labels.numpy()
    correct = np.sum(pred == labels_np)
    return correct / len(labels_np)

# 保存模型
def save_model(model, path):
    model_state = {}
    all_params = model.all_parameters()
    for name, param in all_params.items():
        model_state[name] = param.numpy()
    with open(path, 'wb') as f:
        pickle.dump(model_state, f)
    print(f"Model saved to {path}")

# 加载模型
def load_model(model, path):
    with open(path, 'rb') as f:
        model_state = pickle.load(f)
    all_params = model.all_parameters()
    for name, param_data in model_state.items():
        if name in all_params:
            param = all_params[name]
            param.from_numpy(param_data)
        else:
            print(f"Warning: Parameter {name} not found in model")
    
    print(f"Model loaded from {path}")

if __name__ == "__main__":
    BATCH_SIZE = 128
    EPOCHS = 50
    lr = 0.001
    model = ResNet()
    optimizer = AdamWOptimizer(model, lr=lr)
    criterion = layer.CrossEntropyLoss()

    mode = 'ALL' # 'TRAIN', 'TEST', 'ALL'
    save_path = "./model.pkl"

    best_acc = 0.0
    
    # 数据增强和预处理
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    trainData = torchvision.datasets.CIFAR10('./data/', train=True, transform=train_transform, download=True)
    testData = torchvision.datasets.CIFAR10('./data/', train=False, transform=test_transform)
    
    # 优化加载器参数配置
    trainDataLoader = torch.utils.data.DataLoader(
        dataset=trainData, 
        batch_size=BATCH_SIZE, 
        shuffle=True,
        num_workers=4, # 使用4个工作进程加载数据
        persistent_workers=True, # 保持工作进程活跃，避免重复创建
        pin_memory=True # 将数据固定在内存中，加速GPU传输
    )
    
    testDataLoader = torch.utils.data.DataLoader(
        dataset=testData, 
        batch_size=BATCH_SIZE,
        num_workers=4,
        persistent_workers=True,
        pin_memory=True
    )
    
    # 训练模型
    if mode in ['TRAIN', 'ALL']:
        for epoch in range(EPOCHS):
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            processBar = tqdm(trainDataLoader, unit='step', desc=f'Epoch {epoch+1}/{EPOCHS} ')
            
            # 训练阶段
            model.train()
            for batch_idx, (data, target) in enumerate(processBar):
                batch_size = data.shape[0]
                
                # 将数据转换为 TensorNode
                data_np = data.numpy().astype(np.float32)
                data_tensor = TensorNode(data_np, device="gpu")
                
                # 将标签转换为 TensorNode
                labels_np = target.numpy().astype(np.float32) # 由于 MyTensor 不支持整数类型，先转为浮点型
                labels_tensor = TensorNode(labels_np, device="gpu")
                
                # 前向传播
                output = model.forward(data_tensor)
                
                # 计算损失
                loss = criterion(output, labels_tensor)
                
                # 计算准确率
                accuracy = compute_accuracy(output, labels_tensor)
                train_correct += int(accuracy * batch_size)
                train_total += batch_size
                
                # 获取损失值
                loss_value = loss.numpy()[0]
                train_loss += loss_value * batch_size

                # 反向传播
                model.zero_grad() # 清空梯度
                loss.backward()
                
                # 使用优化器更新参数
                optimizer.step()
            
            # 计算训练集平均损失和准确率
            train_loss /= len(trainDataLoader.dataset)
            train_acc = train_correct / train_total
            
            # 测试阶段
            model.eval()
            test_correct = 0
            test_total = 0
            
            for data, labels in testDataLoader:
                batch_size = data.shape[0]
                
                data_np = data.numpy().astype(np.float32)
                data_tensor = TensorNode(data_np, device="gpu")
                
                labels_np = labels.numpy().astype(np.float32)
                labels_tensor = TensorNode(labels_np, device="gpu")
                
                # 前向传播
                output = model.forward(data_tensor)
                
                # 计算准确率
                accuracy = compute_accuracy(output, labels_tensor)
                test_correct += int(accuracy * batch_size)
                test_total += batch_size
            
            test_acc = test_correct / test_total
            print(f'Train Acc: {train_acc*100:.2f}%, Test Acc: {test_acc*100:.2f}%')
            
            # 保存最佳模型
            if test_acc > best_acc:
                best_acc = test_acc
                save_model(model, save_path)
                print(f'New best model saved with test accuracy: {test_acc*100:.2f}%')
        
        print(f"Training completed! Best test accuracy: {best_acc*100:.2f}%")
    
    # 加载最佳模型进行最终测试
    if mode in ['TEST', 'ALL']:
        print("Loading best model for final evaluation...")
        load_model(model, save_path)
        model.eval()
        
        final_test_correct = 0
        final_test_total = 0
        
        for data, target in testDataLoader:
            batch_size = data.shape[0]
            
            data_np = data.numpy().astype(np.float32)
            data_tensor = TensorNode(data_np, device="gpu")
            
            labels_np = target.numpy().astype(np.float32)
            labels_tensor = TensorNode(labels_np, device="gpu")
            
            output = model.forward(data_tensor)
            accuracy = compute_accuracy(output, labels_tensor)
            final_test_correct += int(accuracy * batch_size)
            final_test_total += batch_size
        
        final_test_acc = final_test_correct / final_test_total
        print(f"Final test accuracy with best model: {final_test_acc*100:.2f}%")
