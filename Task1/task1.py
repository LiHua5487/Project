import torch
import torchvision
import torch.nn as nn
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
import os
import shutil

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5, stride=1, padding=0),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(in_features=16 * 5 * 5, out_features=84),
            nn.ReLU(),
            nn.Linear(84, 10)
        )
    
    def forward(self, input):
        output = self.model(input)
        return output

device = "cuda:0" if torch.cuda.is_available() else "cpu"
transform = torchvision.transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

def setup_experiment_log_dir(base_dir="logs", experiment_name="default"):
    log_dir = os.path.join(base_dir, experiment_name)
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir)
    return log_dir

if __name__ == "__main__":
    BATCH_SIZE = 256
    EPOCHS = 10
    lr = 0.03
    momentum = 0.9

    # 指定实验名称
    experiment_name = f"momentum={momentum}"
    print(f"Experiment Name: {experiment_name}")
    log_dir = setup_experiment_log_dir(base_dir="logs", experiment_name=experiment_name)
    
    # 创建 TensorBoard writer
    writer = SummaryWriter(log_dir)

    trainData = torchvision.datasets.CIFAR10('./data/', train=True, transform=transform, download=True)
    testData = torchvision.datasets.CIFAR10('./data/', train=False, transform=transform)
    trainDataLoader = torch.utils.data.DataLoader(dataset=trainData, batch_size=BATCH_SIZE, shuffle=True)
    testDataLoader = torch.utils.data.DataLoader(dataset=testData, batch_size=BATCH_SIZE)
    
    net = CNN().to(device)
    print(net)

    lossF = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr, momentum)

    history = {'Train Loss': [], 'Test Loss': [], 'Test Accuracy': []}
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    
    for epoch in range(1, EPOCHS + 1):
        # 训练阶段
        processBar = tqdm(trainDataLoader, unit='step', desc=f'Epoch {epoch}/{EPOCHS}')
        epoch_train_loss = 0.0
        net.train(True) # 设为训练模式
        for step, (trainImgs, labels) in enumerate(processBar):
            trainImgs, labels = trainImgs.to(device), labels.to(device) # 加载数据
            net.zero_grad() # 清空梯度
            outputs = net(trainImgs) # 前向传播
            loss = lossF(outputs, labels) # 计算损失
            loss.backward() # 反向传播
            optimizer.step() # 优化器更新参数
            epoch_train_loss += loss.item() # .item()将张量中的单个值转换为Python标量
            processBar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        epoch_train_loss /= len(trainDataLoader)
        history['Train Loss'].append(epoch_train_loss)
        writer.add_scalar('Train Loss', epoch_train_loss, epoch)

        # 测试阶段
        net.eval() # 设为评估模式
        epoch_test_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        class_correct = [0] * 10
        class_total = [0] * 10

        with torch.no_grad():
            for testImgs, labels in testDataLoader:
                testImgs, labels = testImgs.to(device), labels.to(device)
                outputs = net(testImgs)
                loss = lossF(outputs, labels)
                epoch_test_loss += loss.item()

                # 计算准确率
                _, predicted = torch.max(outputs.data, 1)
                total_samples += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
                
                c = (predicted == labels).squeeze() # .squeeze()移除维度为1的维度，确保结果是一维的
                for i in range(len(labels)):
                    label = labels[i]
                    class_correct[label] += c[i].item()
                    class_total[label] += 1
        
        epoch_test_loss /= len(testDataLoader)
        accuracy = correct_predictions / total_samples
        history['Test Loss'].append(epoch_test_loss)
        history['Test Accuracy'].append(accuracy)
        writer.add_scalar('Test Loss', epoch_test_loss, epoch)
        writer.add_scalar('Test Accuracy', accuracy, epoch)

        # 打印每个epoch的损失和准确率
        print(f"Epoch {epoch} - Train Loss: {epoch_train_loss:.4f}, Test Loss: {epoch_test_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        # 打印class-wise的准确率
        print("Class-wise Accuracy:")
        for i in range(10):
            if class_total[i] > 0:
                class_accuracy = 100 * class_correct[i] / class_total[i]
                print(f'{classes[i]}: {class_accuracy:.2f}%')
            else:
                print(f'{classes[i]}: No samples')
        print()
    
    writer.close()
    torch.save(net, './model.pth')