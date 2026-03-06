import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import torchvision
import torchvision.transforms as transforms
import time
import os
from tqdm import tqdm

BATCH_SIZE = 128
LR = 0.001
WEIGHT_DECAY = 5e-4
EPOCHS = 10
NUM_CLASSES = 10


DATA_DIR = './data'

def setup(rank, world_size):
    """设置分布式训练环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # 初始化进程组
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

def cleanup():
    """清理分布式训练环境"""
    dist.destroy_process_group()

def get_dataloaders(rank, world_size, batch_size=BATCH_SIZE):
    """获取训练和测试数据加载器"""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=transform_test)

    # 分布式采样器
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        trainset, num_replicas=world_size, rank=rank, shuffle=True)
    
    test_sampler = torch.utils.data.distributed.DistributedSampler(
        testset, num_replicas=world_size, rank=rank, shuffle=False)

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, sampler=train_sampler,
        num_workers=0, pin_memory=True)
    
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, sampler=test_sampler,
        num_workers=0, pin_memory=True)

    return trainloader, testloader, train_sampler, test_sampler

def get_single_gpu_dataloaders(batch_size=BATCH_SIZE):
    """获取单GPU训练的数据加载器"""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform_train)
    
    testset = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=transform_test)

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=0)

    return trainloader, testloader

def create_model():
    """创建ResNet34模型"""
    # 检查torchvision版本以兼容新旧API
    try:
        # 新版本API (torchvision >= 0.13)
        model = torchvision.models.resnet34(weights=None, num_classes=NUM_CLASSES)
    except TypeError:
        # 旧版本API (torchvision < 0.13)
        model = torchvision.models.resnet34(pretrained=False, num_classes=NUM_CLASSES)
    
    # 修改第一层卷积以适应CIFAR-10的32x32图像
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # 移除最大池化层，因为图像较小
    return model

def train_epoch(model, trainloader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(trainloader, desc=f'Epoch {epoch+1} ', leave=True)
    
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        train_acc = 100. * correct / total
        avg_loss = running_loss / (batch_idx + 1)
        pbar.set_postfix({'Loss': f'{avg_loss:.4f}', 'Acc': f'{train_acc:.2f}%'})
    
    train_acc = 100. * correct / total
    avg_loss = running_loss / len(trainloader)
    
    return avg_loss, train_acc

def test_epoch(model, testloader, criterion, device):
    """测试一个epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    test_acc = 100. * correct / total
    avg_loss = running_loss / len(testloader)
    
    return avg_loss, test_acc

def single_gpu_train():
    """单GPU训练"""
    print("开始单GPU训练")
    
    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
    print(f"使用设备: {device}")
    
    trainloader, testloader = get_single_gpu_dataloaders()
    model = create_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, 
                          weight_decay=WEIGHT_DECAY)
    
    best_acc = 0.0
    best_model_state = None
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_epoch(model, trainloader, criterion, optimizer, device, epoch)
        test_loss, test_acc = test_epoch(model, testloader, criterion, device)
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, f'model_single_gpu.pth')
        
        print(f'Train ACC: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%')
    
    total_time = time.time() - start_time
    
    print(f"单GPU训练完成!")
    print(f"总耗时: {total_time:.2f}秒")
    
    return total_time

def ddp_train(rank, world_size):
    """DDP训练函数"""
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    trainloader, testloader, train_sampler, test_sampler = get_dataloaders(rank, world_size)
    model = create_model().to(device)
    model = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, 
                          weight_decay=WEIGHT_DECAY)
    
    best_acc = 0.0

    if rank == 0:
        print(f"开始DDP训练，使用{world_size}个GPU")
    
    for epoch in range(EPOCHS):
        train_sampler.set_epoch(epoch)
        
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        if rank == 0:
            pbar = tqdm(trainloader, desc=f'Epoch {epoch+1} ', leave=True)
        else:
            pbar = trainloader
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()
            
            if rank == 0:
                train_acc = 100. * train_correct / train_total
                avg_loss = train_loss / (batch_idx + 1)
                pbar.set_postfix({'Loss': f'{avg_loss:.4f}', 'Acc': f'{train_acc:.2f}%'})
        
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                test_loss += loss.item()
                _, predicted = outputs.max(1)
                test_total += targets.size(0)
                test_correct += predicted.eq(targets).sum().item()
        
        train_loss = train_loss / len(trainloader)
        train_acc = 100. * train_correct / train_total
        test_loss = test_loss / len(testloader)
        test_acc = 100. * test_correct / test_total
        
        if rank == 0:
            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(model.module.state_dict(), f'model_ddp_{world_size}gpu.pth')
            
            print(f'Train ACC: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%')
    
    cleanup()

def run_ddp_training(world_size):
    """运行DDP训练"""
    start_time = time.time()
    
    mp.spawn(ddp_train,
             args=(world_size,),
             nprocs=world_size,
             join=True)
    
    total_time = time.time() - start_time
    
    print(f"DDP训练完成 (使用 {world_size} GPU)!")
    print(f"总耗时: {total_time:.2f}秒")
    
    return total_time

if __name__ == "__main__":
    print("PyTorch单GPU与DDP训练时间对比")
    print(f"使用ResNet34模型，CIFAR-10数据集")
    print(f"训练 {EPOCHS} 个epoch")
    print(f"批量大小: {BATCH_SIZE}")
    
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"检测到 {num_gpus} 个可用GPU")
    else:
        print("没有检测到GPU，将使用CPU训练")
        num_gpus = 0

    # DDP训练（使用最多4个GPU）
    ddp_time = run_ddp_training(min(4, num_gpus)) if num_gpus > 1 else None
    
    # 单GPU训练
    single_time = single_gpu_train()

    print("\n训练时间对比结果:")
    if ddp_time is not None:
        print(f"DDP训练时间: {ddp_time:.2f} 秒")
    else:
        print("DDP训练未执行 (需要至少2个GPU)")
    print(f"单GPU训练时间: {single_time:.2f} 秒")
