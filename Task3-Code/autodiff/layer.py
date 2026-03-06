import sys
import ctypes
import numpy as np

dll_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64\cublas64_13.dll"
ctypes.CDLL(dll_path)
try:
    import MyTensor as tt
    import MyGo as go
except ImportError as e:
    print(f"Error importing custom modules: {e}")
    print("Make sure MyTensor and MyGo are properly compiled")
    sys.exit(1)

from autodiff.autograd import TensorNode, TensorOp, relu, reshape

# =============== 神经网络层操作 ================

# 全连接层
class LinearOp(TensorOp):
    """
    输入：x, weight, bias
    """
    def compute(self, x: TensorNode, weight: TensorNode, bias: TensorNode) -> TensorNode:
        x_data = x.realize_cached_data()
        w_data = weight.realize_cached_data()
        b_data = bias.realize_cached_data()
        # 获取形状
        N = x_data.shape[0]
        Cin = x_data.shape[1] if len(x_data.shape) == 2 else np.prod(x_data.shape[1:])
        Cout = w_data.shape[0]
        # 确保输入是二维的
        if len(x_data.shape) != 2:
            x_2d = tt.reshape(x_data, [N, Cin])
        else:
            x_2d = x_data
        # 输出张量
        out_data = tt.Tensor([N, Cout], x_data.device)
        go.fc_forward(
            x_2d.get_gpudata(), out_data.get_gpudata(),
            w_data.get_gpudata(), b_data.get_gpudata(),
            N, Cin, Cout
        )
        if len(x_data.shape) != 2:
            out_data = tt.reshape(out_data, [N, Cout])  # 保持二维
        return TensorNode(out_data)

    def gradient(self, out_grad: TensorNode, node: TensorNode):
        x, weight, bias = node.inputs
        x_data = x.realize_cached_data()
        w_data = weight.realize_cached_data()
        b_data = bias.realize_cached_data()
        N = x_data.shape[0]
        Cin = x_data.shape[1] if len(x_data.shape) == 2 else np.prod(x_data.shape[1:])
        Cout = w_data.shape[0]

        grad_x = TensorNode(tt.Tensor(list(x_data.shape), x_data.device))
        grad_w = TensorNode(tt.Tensor(list(w_data.shape), w_data.device))
        grad_b = TensorNode(tt.Tensor(list(b_data.shape), b_data.device))

        go.fc_backward(
            x_data.get_gpudata(), w_data.get_gpudata(), b_data.get_gpudata(),
            N, Cin, Cout,
            out_grad.realize_cached_data().get_gpudata(),
            grad_x.realize_cached_data().get_gpudata(),
            grad_w.realize_cached_data().get_gpudata(),
            grad_b.realize_cached_data().get_gpudata()
        )
        return grad_x, grad_w, grad_b

# 卷积层
class Conv2dOp(TensorOp):
    """
    输入：x, weight（MyGo中实现的卷积不含 bias 项）
    参数：kernel_size, stride, padding
    """
    def __init__(self, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def compute(self, x: TensorNode, weight: TensorNode) -> TensorNode:
        x_data = x.realize_cached_data()
        w_data = weight.realize_cached_data()
        N, Cin, H, W = x_data.shape
        Cout = w_data.shape[0]
        
        # 计算输出尺寸
        out_h = (H + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_w = (W + 2 * self.padding - self.kernel_size) // self.stride + 1
        
        out_data = tt.Tensor([N, Cout, out_h, out_w], x_data.device)
        go.conv_forward(
            x_data.get_gpudata(), out_data.get_gpudata(),
            w_data.get_gpudata(),
            N, Cin, Cout, H, W,
            self.kernel_size, self.stride, self.padding
        )
        return TensorNode(out_data)

    def gradient(self, out_grad: TensorNode, node: TensorNode):
        x, weight = node.inputs
        x_data = x.realize_cached_data()
        w_data = weight.realize_cached_data()
        N, Cin, H, W = x_data.shape
        Cout = w_data.shape[0]

        grad_x = TensorNode(tt.Tensor(list(x_data.shape), x_data.device))
        grad_w = TensorNode(tt.Tensor(list(w_data.shape), w_data.device))

        go.conv_backward(
            x_data.get_gpudata(), w_data.get_gpudata(),
            N, Cin, Cout, H, W,
            self.kernel_size, self.stride, self.padding,
            out_grad.realize_cached_data().get_gpudata(),
            grad_x.realize_cached_data().get_gpudata(),
            grad_w.realize_cached_data().get_gpudata()
        )
        return grad_x, grad_w

# 最大池化层
class MaxPool2dOp(TensorOp):
    """
    输入：x
    参数：kernel_size, stride
    """
    def __init__(self, kernel_size: int, stride: int):
        self.kernel_size = kernel_size
        self.stride = stride
        self.mask = None  # 用于存储前向传播的 mask

    def compute(self, x: TensorNode) -> TensorNode:
        x_data = x.realize_cached_data()
        N, C, H, W = x_data.shape
        out_h = (H - self.kernel_size) // self.stride + 1
        out_w = (W - self.kernel_size) // self.stride + 1
        out_data = tt.Tensor([N, C, out_h, out_w], x_data.device)
        mask_data = tt.Tensor([N, C, out_h, out_w], x_data.device)
        go.maxpool_forward(
            x_data.get_gpudata(), out_data.get_gpudata(), mask_data.get_gpudata(),
            N, C, H, W, self.kernel_size, self.stride
        )
        # 保存 mask 用于反向传播
        self.mask = mask_data
        return TensorNode(out_data)

    def gradient(self, out_grad: TensorNode, node: TensorNode):
        x = node.inputs[0]
        x_data = x.realize_cached_data()
        N, C, H, W = x_data.shape
        grad_x = TensorNode(tt.Tensor(list(x_data.shape), x_data.device))
        go.maxpool_backward(
            out_grad.realize_cached_data().get_gpudata(),
            grad_x.realize_cached_data().get_gpudata(),
            self.mask.get_gpudata(),
            N, C, H, W, self.kernel_size, self.stride
        )
        return grad_x,

# 全局平均池化层
class GlobalAvgPool2dOp(TensorOp):
    """
    输入：x
    输入形状：(N, C, H, W) 输出形状：(N, C)
    """
    def compute(self, x: TensorNode) -> TensorNode:
        x_data = x.realize_cached_data()
        # 确保输入是四维的 (N, C, H, W)
        if len(x_data.shape) != 4:
            raise ValueError(f"GlobalAvgPool2d expects 4D input (N, C, H, W), got shape {x_data.shape}")
        
        N, C, H, W = x_data.shape
        # 输出形状为 (N, C)
        out_data = tt.Tensor([N, C], x_data.device)
        
        go.global_avg_pool_forward(
            x_data.get_gpudata(), out_data.get_gpudata(),
            N, C, H, W
        )
        return TensorNode(out_data)

    def gradient(self, out_grad: TensorNode, node: TensorNode):
        x = node.inputs[0]
        x_data = x.realize_cached_data()
        N, C, H, W = x_data.shape
        
        grad_x = TensorNode(tt.Tensor(list(x_data.shape), x_data.device))
        
        go.global_avg_pool_backward(
            out_grad.realize_cached_data().get_gpudata(),
            grad_x.realize_cached_data().get_gpudata(),
            N, C, H, W
        )
        return grad_x,

# Softmax
class SoftmaxOp(TensorOp):
    def compute(self, x: TensorNode) -> TensorNode:
        x_data = x.realize_cached_data()
        N = x_data.shape[0]
        C = x_data.shape[1] if len(x_data.shape) == 2 else x_data.shape[-1]
        # 确保输入是二维的 (N, C)
        if len(x_data.shape) != 2:
            x_2d = tt.reshape(x_data, [N, C])
        else:
            x_2d = x_data
        out_data = tt.Tensor([N, C], x_data.device)
        go.softmax(x_2d.get_gpudata(), out_data.get_gpudata(), N, C)
        if len(x_data.shape) != 2:
            out_data = tt.reshape(out_data, list(x_data.shape))
        return TensorNode(out_data)

    def gradient(self, out_grad: TensorNode, node: TensorNode):
        # Softmax 的梯度通常与交叉熵损失一起计算，这里暂不实现
        raise NotImplementedError("Softmax gradient should be combined with cross-entropy loss")

# 交叉熵损失
class CrossEntropyLossOp(TensorOp):
    """
    输入：logits, labels
    """
    def compute(self, logits: TensorNode, labels: TensorNode) -> TensorNode:
        logits_data = logits.realize_cached_data()
        labels_data = labels.realize_cached_data()
        N = logits_data.shape[0]
        C = logits_data.shape[1] if len(logits_data.shape) == 2 else logits_data.shape[-1]
        # 确保 logits 是二维的
        if len(logits_data.shape) != 2:
            logits_2d = tt.reshape(logits_data, [N, C])
        else:
            logits_2d = logits_data
        loss_data = tt.Tensor([1], logits_data.device)
        go.CELoss(
            logits_2d.get_gpudata(), labels_data.get_gpudata(),
            loss_data.get_gpudata(), N, C
        )
        return TensorNode(loss_data)

    def gradient(self, out_grad: TensorNode, node: TensorNode):
        logits, labels = node.inputs
        logits_data = logits.realize_cached_data()
        labels_data = labels.realize_cached_data()
        N = logits_data.shape[0]
        C = logits_data.shape[1] if len(logits_data.shape) == 2 else logits_data.shape[-1]
        if len(logits_data.shape) != 2:
            logits_2d = tt.reshape(logits_data, [N, C])
        else:
            logits_2d = logits_data
        grad_data = tt.Tensor([N, C], logits_data.device)
        go.CELoss_backward(
            logits_2d.get_gpudata(), labels_data.get_gpudata(),
            grad_data.get_gpudata(), N, C
        )
        if len(logits_data.shape) != 2:
            grad_data = tt.reshape(grad_data, list(logits_data.shape))
        grad_logits = TensorNode(grad_data)
        # 对 labels 的梯度为 0
        grad_labels = TensorNode(tt.Tensor(list(labels_data.shape), labels_data.device))
        tt.fill(grad_labels.realize_cached_data(), 0.0)
        return grad_logits, grad_labels

# BatchNorm1d层
class BatchNorm1dOp(TensorOp):
    """
    输入：x, gamma, beta, running_mean, running_var
    参数：num_features, eps, momentum, training
    """
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, training: bool = True):
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.training = training
        # 缓存用于反向传播
        self.x_hat = None  # 归一化后的值
        self.mean = None   # 批均值
        self.var = None    # 批方差

    def compute(self, x: TensorNode, gamma: TensorNode, beta: TensorNode, 
                running_mean: TensorNode, running_var: TensorNode) -> TensorNode:
        x_data = x.realize_cached_data()
        gamma_data = gamma.realize_cached_data()
        beta_data = beta.realize_cached_data()
        running_mean_data = running_mean.realize_cached_data()
        running_var_data = running_var.realize_cached_data()
        
        N = x_data.shape[0]
        C = x_data.shape[1]
        
        # 确保输入是二维的 (N, C)
        if len(x_data.shape) != 2:
            raise ValueError(f"BatchNorm1d expects 2D input (N, C), got shape {x_data.shape}")
        
        if C != self.num_features:
            raise ValueError(f"Expected {self.num_features} features, got {C}")
        
        out_data = tt.Tensor([N, C], x_data.device)
        
        if self.training:
            x_hat_data = tt.Tensor([N, C], x_data.device)
            mean_data = tt.Tensor([C], x_data.device)
            var_data = tt.Tensor([C], x_data.device)
            
            go.batchnorm_forward_train(
                x_data.get_gpudata(), gamma_data.get_gpudata(), beta_data.get_gpudata(),
                running_mean_data.get_gpudata(), running_var_data.get_gpudata(), self.momentum,
                out_data.get_gpudata(), x_hat_data.get_gpudata(), 
                mean_data.get_gpudata(), var_data.get_gpudata(),
                N, C, self.eps
            )
            
            # 缓存用于反向传播
            self.x_hat = x_hat_data
            self.mean = mean_data
            self.var = var_data
        else:
            go.batchnorm_forward_eval(
                x_data.get_gpudata(), gamma_data.get_gpudata(), beta_data.get_gpudata(),
                running_mean_data.get_gpudata(), running_var_data.get_gpudata(),
                out_data.get_gpudata(), N, C, self.eps
            )
        
        return TensorNode(out_data)

    def gradient(self, out_grad: TensorNode, node: TensorNode):
        if not self.training:
            raise RuntimeError("gradient can only be computed in training mode")
        
        x, gamma, beta, running_mean, running_var = node.inputs
        x_data = x.realize_cached_data()
        gamma_data = gamma.realize_cached_data()
        out_grad_data = out_grad.realize_cached_data()
        
        N = x_data.shape[0]
        C = x_data.shape[1]
        
        # 使用缓存的中间结果
        if self.x_hat is None or self.var is None:
            raise RuntimeError("Intermediate values not cached for backward pass")
        
        grad_gamma_data = tt.Tensor([C], gamma_data.device)
        grad_beta_data = tt.Tensor([C], gamma_data.device)
        grad_input_data = tt.Tensor([N, C], x_data.device)
        
        go.batchnorm_backward(
            out_grad_data.get_gpudata(),
            self.x_hat.get_gpudata(),
            gamma_data.get_gpudata(),
            self.var.get_gpudata(),
            grad_gamma_data.get_gpudata(),
            grad_beta_data.get_gpudata(),
            grad_input_data.get_gpudata(),
            N, C, self.eps
        )
        
        grad_x = TensorNode(grad_input_data)
        grad_gamma = TensorNode(grad_gamma_data)
        grad_beta = TensorNode(grad_beta_data)
        
        # running_mean和running_var不需要梯度
        grad_running_mean = TensorNode(tt.Tensor(list(running_mean.realize_cached_data().shape), 
                                                running_mean.realize_cached_data().device))
        tt.fill(grad_running_mean.realize_cached_data(), 0.0)
        
        grad_running_var = TensorNode(tt.Tensor(list(running_var.realize_cached_data().shape), 
                                               running_var.realize_cached_data().device))
        tt.fill(grad_running_var.realize_cached_data(), 0.0)
        
        return grad_x, grad_gamma, grad_beta, grad_running_mean, grad_running_var

# BatchNorm2d层
class BatchNorm2dOp(TensorOp):
    """
    输入：x, gamma, beta, running_mean, running_var
    参数：num_features, eps, momentum, training
    输入形状：(N, C, H, W)
    """
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, training: bool = True):
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.training = training
        # 缓存用于反向传播
        self.x_hat = None  # 归一化后的值（重塑后）
        self.mean = None   # 批均值
        self.var = None    # 批方差
        self.original_shape = None  # 原始输入形状

    def compute(self, x: TensorNode, gamma: TensorNode, beta: TensorNode,
                running_mean: TensorNode, running_var: TensorNode) -> TensorNode:
        x_data = x.realize_cached_data()
        gamma_data = gamma.realize_cached_data()
        beta_data = beta.realize_cached_data()
        running_mean_data = running_mean.realize_cached_data()
        running_var_data = running_var.realize_cached_data()
        
        N, C, H, W = x_data.shape
        
        # 确保输入是四维的 (N, C, H, W)
        if len(x_data.shape) != 4:
            raise ValueError(f"BatchNorm2d expects 4D input (N, C, H, W), got shape {x_data.shape}")
        
        if C != self.num_features:
            raise ValueError(f"Expected {self.num_features} features, got {C}")
        
        # 重塑为二维 (N*H*W, C)
        new_N = N * H * W
        x_2d = tt.reshape(x_data, [new_N, C])
        out_data_2d = tt.Tensor([new_N, C], x_data.device)
        
        if self.training:
            x_hat_data = tt.Tensor([new_N, C], x_data.device)
            mean_data = tt.Tensor([C], x_data.device)
            var_data = tt.Tensor([C], x_data.device)
            
            go.batchnorm_forward_train(
                x_2d.get_gpudata(), gamma_data.get_gpudata(), beta_data.get_gpudata(),
                running_mean_data.get_gpudata(), running_var_data.get_gpudata(), self.momentum,
                out_data_2d.get_gpudata(), x_hat_data.get_gpudata(),
                mean_data.get_gpudata(), var_data.get_gpudata(),
                new_N, C, self.eps
            )
            
            # 缓存用于反向传播
            self.x_hat = x_hat_data
            self.mean = mean_data
            self.var = var_data
            self.original_shape = (N, C, H, W)
        else:
            go.batchnorm_forward_eval(
                x_2d.get_gpudata(), gamma_data.get_gpudata(), beta_data.get_gpudata(),
                running_mean_data.get_gpudata(), running_var_data.get_gpudata(),
                out_data_2d.get_gpudata(), new_N, C, self.eps
            )
        
        # 将输出重塑回四维
        out_data = tt.reshape(out_data_2d, [N, C, H, W])
        return TensorNode(out_data)

    def gradient(self, out_grad: TensorNode, node: TensorNode):
        if not self.training:
            raise RuntimeError("gradient can only be computed in training mode")
        
        x, gamma, beta, running_mean, running_var = node.inputs
        x_data = x.realize_cached_data()
        gamma_data = gamma.realize_cached_data()
        out_grad_data = out_grad.realize_cached_data()
        
        N, C, H, W = x_data.shape
        new_N = N * H * W
        
        # 使用缓存的中间结果
        if self.x_hat is None or self.var is None:
            raise RuntimeError("Intermediate values not cached for backward pass")
        
        # 将梯度重塑为二维
        out_grad_2d = tt.reshape(out_grad_data, [new_N, C])
        
        grad_gamma_data = tt.Tensor([C], gamma_data.device)
        grad_beta_data = tt.Tensor([C], gamma_data.device)
        grad_input_2d = tt.Tensor([new_N, C], x_data.device)
        
        go.batchnorm_backward(
            out_grad_2d.get_gpudata(),
            self.x_hat.get_gpudata(),
            gamma_data.get_gpudata(),
            self.var.get_gpudata(),
            grad_gamma_data.get_gpudata(),
            grad_beta_data.get_gpudata(),
            grad_input_2d.get_gpudata(),
            new_N, C, self.eps
        )
        
        # 将输入梯度重塑回四维
        grad_input_data = tt.reshape(grad_input_2d, [N, C, H, W])
        
        grad_x = TensorNode(grad_input_data)
        grad_gamma = TensorNode(grad_gamma_data)
        grad_beta = TensorNode(grad_beta_data)
        
        # running_mean和running_var不需要梯度
        grad_running_mean = TensorNode(tt.Tensor(list(running_mean.realize_cached_data().shape),
                                                running_mean.realize_cached_data().device))
        tt.fill(grad_running_mean.realize_cached_data(), 0.0)
        
        grad_running_var = TensorNode(tt.Tensor(list(running_var.realize_cached_data().shape),
                                               running_var.realize_cached_data().device))
        tt.fill(grad_running_var.realize_cached_data(), 0.0)
        
        return grad_x, grad_gamma, grad_beta, grad_running_mean, grad_running_var

# ================ 封装 ================

from autodiff.module import Module, kaiming_init

class Linear(Module):
    def __init__(self, in_features: int, out_features: int, device: str = "gpu"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = TensorNode([out_features, in_features], device=device, requires_grad=True)
        self.bias = TensorNode([out_features], device=device, requires_grad=True)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        self.weight.from_numpy(kaiming_init([self.out_features, self.in_features]))
        self.bias.from_numpy(np.zeros(self.out_features, dtype=np.float32))
    
    def forward(self, x: TensorNode) -> TensorNode:
        return LinearOp()(x, self.weight, self.bias)
    
    def trainable_parameters(self):
        return [self.weight, self.bias]
    
    def all_parameters(self):
        return {"weight": self.weight, "bias": self.bias}

class Conv2d(Module):
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int = 3, stride: int = 1, padding: int = 1, 
                 device: str = "gpu"):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        self.weight = TensorNode([out_channels, in_channels, kernel_size, kernel_size], 
                                device=device, requires_grad=True)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        self.weight.from_numpy(kaiming_init([self.out_channels, self.in_channels, 
                                            self.kernel_size, self.kernel_size]))
    
    def forward(self, x: TensorNode) -> TensorNode:
        return Conv2dOp(self.kernel_size, self.stride, self.padding)(x, self.weight)
    
    def trainable_parameters(self):
        return [self.weight]
    
    def all_parameters(self):
        return {"weight": self.weight}

class MaxPool2d(Module):
    def __init__(self, kernel_size: int = 2, stride: int = 2):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
    
    def forward(self, x: TensorNode) -> TensorNode:
        return MaxPool2dOp(self.kernel_size, self.stride)(x)
    
    def trainable_parameters(self):
        return []
    
    def all_parameters(self):
        return {}

class BatchNorm1d(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, device: str = "gpu"):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        
        self.gamma = TensorNode([num_features], device=device, requires_grad=True)
        self.beta = TensorNode([num_features], device=device, requires_grad=True)
        self.running_mean = TensorNode([num_features], device=device, requires_grad=False)
        self.running_var = TensorNode([num_features], device=device, requires_grad=False)
        
        self._initialize_parameters()
    
    def _initialize_parameters(self):
        self.gamma.from_numpy(np.ones(self.num_features, dtype=np.float32))
        self.beta.from_numpy(np.zeros(self.num_features, dtype=np.float32))
        self.running_mean.from_numpy(np.zeros(self.num_features, dtype=np.float32))
        self.running_var.from_numpy(np.ones(self.num_features, dtype=np.float32))
    
    def forward(self, x: TensorNode) -> TensorNode:
        training = self.is_training()
        return BatchNorm1dOp(self.num_features, self.eps, self.momentum, training)(
            x, self.gamma, self.beta, self.running_mean, self.running_var
        )
    
    def trainable_parameters(self):
        return [self.gamma, self.beta]
    
    def all_parameters(self):
        return {
            "gamma": self.gamma,
            "beta": self.beta,
            "running_mean": self.running_mean,
            "running_var": self.running_var
        }

class BatchNorm2d(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, device: str = "gpu"):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        
        self.gamma = TensorNode([num_features], device=device, requires_grad=True)
        self.beta = TensorNode([num_features], device=device, requires_grad=True)
        self.running_mean = TensorNode([num_features], device=device, requires_grad=False)
        self.running_var = TensorNode([num_features], device=device, requires_grad=False)
        
        self._initialize_parameters()
    
    def _initialize_parameters(self):
        self.gamma.from_numpy(np.ones(self.num_features, dtype=np.float32))
        self.beta.from_numpy(np.zeros(self.num_features, dtype=np.float32))
        self.running_mean.from_numpy(np.zeros(self.num_features, dtype=np.float32))
        self.running_var.from_numpy(np.ones(self.num_features, dtype=np.float32))
    
    def forward(self, x: TensorNode) -> TensorNode:
        training = self.is_training()
        return BatchNorm2dOp(self.num_features, self.eps, self.momentum, training)(
            x, self.gamma, self.beta, self.running_mean, self.running_var
        )
    
    def trainable_parameters(self):
        return [self.gamma, self.beta]
    
    def all_parameters(self):
        return {
            "gamma": self.gamma,
            "beta": self.beta,
            "running_mean": self.running_mean,
            "running_var": self.running_var
        }

class GlobalAvgPool2d(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: TensorNode) -> TensorNode:
        return GlobalAvgPool2dOp()(x)
    
    def trainable_parameters(self):
        return []
    
    def all_parameters(self):
        return {}

class Flatten(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: TensorNode) -> TensorNode:
        x_data = x.realize_cached_data()
        shape = list(x_data.shape)
        
        if len(shape) <= 1:
            return x
        
        batch_size = shape[0]
        flattened_size = np.prod(shape[1:])
        
        return reshape(x, [batch_size, flattened_size])
    
    def trainable_parameters(self):
        return []
    
    def all_parameters(self):
        return {}

class ReLU(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: TensorNode) -> TensorNode:
        return relu(x)
    
    def trainable_parameters(self):
        return []
    
    def all_parameters(self):
        return {}

class CrossEntropyLoss:
    def __call__(self, logits: TensorNode, labels: TensorNode) -> TensorNode:
        return CrossEntropyLossOp()(logits, labels)
