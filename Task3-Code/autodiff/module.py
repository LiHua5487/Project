import ctypes
import sys
import numpy as np

dll_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64\cublas64_13.dll"
ctypes.CDLL(dll_path)
try:
    import MyTensor as tt
    import MyGo as go
except ImportError as e:
    print(f"Error importing custom modules: {e}")
    print("Make sure go and tt are properly compiled")
    sys.exit(1)

import autodiff.layer as layer

def kaiming_init(shape):
    """He初始化"""
    fan_in = np.prod(shape[1:])
    std  = np.sqrt(2.0 / fan_in)
    return np.random.randn(*shape).astype(np.float32) * std

class Module:
    """神经网络模型基类"""
    def __init__(self):
        self.training = True
        self._modules = {}
    
    def __setattr__(self, name, value):
        if isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)
    
    def train(self):
        self.training = True
    
    def eval(self):
        self.training = False
    
    def is_training(self) -> bool:
        return self.training
    
    def forward(self, x):
        """前向传播虚函数"""
        raise NotImplementedError("forward method must be implemented by subclass")
    
    def trainable_parameters(self):
        """获取所有可训练参数，为了优化器使用，返回列表"""
        params = []
        for module in self._modules.values():
            params.extend(module.trainable_parameters())
        return params
    
    def all_parameters(self):
        """获取所有参数，为了保存和加载模型使用，返回字典"""
        all_params = {}
        for module_name, module in self._modules.items():
            module_params = module.all_parameters()
            for param_name, param in module_params.items():
                all_params[f"{module_name}.{param_name}"] = param
        return all_params
    
    def zero_grad(self):
        """清空所有可训练参数的梯度"""
        for param in self.trainable_parameters():
            if param.grad is not None:
                tt.fill(param.grad.realize_cached_data(), 0.0)
    
    def __call__(self, x):
        return self.forward(x)
    
    def __repr__(self):
        return f"{self.__class__.__name__}(training={self.training})"

class Sequential(Module):
    """
    顺序容器，按顺序执行多个模块
    使用方式：Sequential(module1, module2, module3, ...)
    """
    def __init__(self, *modules):
        super().__init__()
        self._module_list = list(modules)
        for i, module in enumerate(self._module_list):
            self._modules[f"module_{i}"] = module
    
    def forward(self, x):
        for module in self._module_list:
            x = module(x)
        return x
    
    def __repr__(self):
        module_str = "\n  ".join([repr(m) for m in self._module_list])
        return f"Sequential(\n  {module_str}\n)"

class ResBlock(Module):
    """
    基本的残差块：两个3x3卷积层，带有残差连接
    如果输入输出通道数不同或stride != 1，使用1x1卷积调整shortcut
    """
    def __init__(self, in_channels: int, out_channels: int, 
                 stride: int = 1, device: str = "gpu"):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        # 主路径：两个3x3卷积层
        self.conv_layers = Sequential(
            layer.Conv2d(in_channels, out_channels, 
                        kernel_size=3, stride=stride, padding=1,
                        device=device),
            layer.BatchNorm2d(out_channels, device=device),
            layer.ReLU(),
            layer.Conv2d(out_channels, out_channels,
                        kernel_size=3, stride=1, padding=1,
                        device=device),
            layer.BatchNorm2d(out_channels, device=device)
        )
        
        # 残差连接路径
        if in_channels != out_channels or stride != 1:
            # 使用1x1卷积下采样，调整通道数
            self.shortcut = Sequential(
                layer.Conv2d(in_channels, out_channels,
                            kernel_size=1, stride=stride, padding=0,
                            device=device),
                layer.BatchNorm2d(out_channels, device=device)
            )
        else:
            self.shortcut = Sequential()
        
        self.relu = layer.ReLU()
    
    def forward(self, x):
        out = self.conv_layers(x)
        shortcut = self.shortcut(x)
        out = out + shortcut
        out = self.relu(out)
        
        return out
    
    def trainable_parameters(self):
        params = []
        params.extend(self.conv_layers.trainable_parameters())
        params.extend(self.shortcut.trainable_parameters())
        return params
    
    def all_parameters(self):
        all_params = {}
        
        # 收集主路径参数
        conv_layers_params = self.conv_layers.all_parameters()
        for name, param in conv_layers_params.items():
            all_params[f"conv_layers.{name}"] = param
        
        # 收集shortcut路径参数
        shortcut_params = self.shortcut.all_parameters()
        for name, param in shortcut_params.items():
            all_params[f"shortcut.{name}"] = param
        
        return all_params
    
    def __repr__(self):
        return (f"ResBlock(in_channels={self.in_channels}, "
                f"out_channels={self.out_channels}, "
                f"stride={self.stride})")
