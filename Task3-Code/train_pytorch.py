import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
import time

# 定义与自定义框架相同的网络架构
class PyTorchModel(nn.Module):
    def __init__(self):
        super(PyTorchModel, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,stride=2),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,stride=2),
            nn.Conv2d(32,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,stride=2),
            nn.Flatten(),
            nn.Linear(32*4*4,32*4*4),
            nn.BatchNorm1d(32*4*4),
            nn.Linear(32*4*4,32*2*2),
            nn.BatchNorm1d(32*2*2),
            nn.Linear(32*2*2,10)
        )
        
        # He初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.model(x)

# 计算准确率
def compute_accuracy(output, labels):
    _, pred = torch.max(output, 1)
    correct = (pred == labels).sum().item()
    return correct / labels.size(0)

# 保存模型
def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"PyTorch model saved to {path}")

# 加载模型
def load_model(model, path):
    model.load_state_dict(torch.load(path))
    print(f"PyTorch model loaded from {path}")

def train_pytorch_model():
    BATCH_SIZE = 128
    EPOCHS = 20
    lr = 0.001
    weight_decay = 0.01
    
    best_acc = 0.0
    save_path = "./model_pytorch.pkl"
    
    # 数据转换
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
    
    # 加载数据集
    trainData = torchvision.datasets.CIFAR10('./data/', train=True, transform=train_transform, download=True)
    testData = torchvision.datasets.CIFAR10('./data/', train=False, transform=test_transform)
    trainDataLoader = torch.utils.data.DataLoader(dataset=trainData, batch_size=BATCH_SIZE, shuffle=True)
    testDataLoader = torch.utils.data.DataLoader(dataset=testData, batch_size=BATCH_SIZE)
    
    # 创建模型
    model = PyTorchModel()
    
    # 使用GPU如果可用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # 记录训练时间
    total_train_time = 0
    
    for epoch in range(EPOCHS):
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        # 开始计时
        epoch_start_time = time.time()
        
        processBar = tqdm(trainDataLoader, unit='step', desc=f'Epoch {epoch+1}/{EPOCHS} ')
        
        # 训练阶段
        model.train()
        for batch_idx, (data, target) in enumerate(processBar):
            data, target = data.to(device), target.to(device)
            
            # 前向传播
            output = model(data)
            loss = criterion(output, target)
            
            # 计算准确率
            accuracy = compute_accuracy(output, target)
            train_correct += int(accuracy * data.size(0))
            train_total += data.size(0)
            train_loss += loss.item() * data.size(0)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # 计算训练时间
        epoch_time = time.time() - epoch_start_time
        total_train_time += epoch_time
        
        # 计算训练集平均损失和准确率
        train_loss /= len(trainDataLoader.dataset)
        train_acc = train_correct / train_total
        
        # 测试阶段
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for data, target in testDataLoader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                accuracy = compute_accuracy(output, target)
                test_correct += int(accuracy * data.size(0))
                test_total += data.size(0)
        
        test_acc = test_correct / test_total
        print(f'Epoch {epoch+1}/{EPOCHS} - Time: {epoch_time:.2f}s - '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}%, '
              f'Test Acc: {test_acc*100:.2f}%')
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            save_model(model, save_path)
            print(f'New best model saved with test accuracy: {test_acc*100:.2f}%')
    
    print(f"\nPyTorch Training completed!")
    print(f"Total training time: {total_train_time:.2f} seconds")
    print(f"Average time per epoch: {total_train_time/EPOCHS:.2f} seconds")
    print(f"Best test accuracy: {best_acc*100:.2f}%")
    
    # 加载最佳模型进行最终测试
    print("\nLoading best model for final evaluation...")
    model.load_state_dict(torch.load(save_path, weights_only=True))
    
    # 最终测试
    model.eval()
    final_test_correct = 0
    final_test_total = 0
    
    with torch.no_grad():
        for data, target in testDataLoader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            accuracy = compute_accuracy(output, target)
            final_test_correct += int(accuracy * data.size(0))
            final_test_total += data.size(0)
    
    final_test_acc = final_test_correct / final_test_total
    print(f"Final test accuracy with best model: {final_test_acc*100:.2f}%")
    
    return total_train_time, best_acc, final_test_acc

if __name__ == "__main__":
    train_pytorch_model()
