import numpy as np
import ctypes
import sys

dll_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64\cublas64_13.dll"
ctypes.CDLL(dll_path)
try:
    import MyTensor as tt
    import MyGo as go
except ImportError as e:
    print(f"Error importing custom modules: {e}")
    print("Make sure go and tt are properly compiled")
    sys.exit(1)

from autodiff.autograd import TensorNode

# SGD+momentum优化器
class SGDOptimizer:
    def __init__(self, model, lr=0.01, momentum=0.9, dampening=0, weight_decay=0.0, nesterov=False):
        self.model = model
        self.lr = lr
        self.momentum = momentum
        self.dampening = dampening
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        
        # 初始化动量缓冲区
        self.v = []
        parameters = model.trainable_parameters()
        for param in parameters:
            self.v.append(TensorNode(param.shape, device=param.device, requires_grad=False))
            zero_array = np.zeros(param.shape, dtype=np.float32)
            self.v[-1].from_numpy(zero_array)
    
    def step(self):
        parameters = self.model.trainable_parameters()
        
        for i, param in enumerate(parameters):
            if param.grad is None:
                continue
            grad = param.grad
            if param.device == "gpu":
                # 应用权重衰减
                if self.weight_decay != 0:
                    grad = grad + param * self.weight_decay
                
                # 动量更新: v = momentum * v + (1 - dampening) * grad
                # 通常dampening=0，所以v = momentum * v + grad
                v_scaled = self.v[i] * self.momentum
                grad_scaled = grad * (1 - self.dampening)
                new_v = v_scaled + grad_scaled
                
                if self.nesterov:
                    # Nesterov动量: param = param - lr * (grad + momentum * new_v)
                    update = grad + new_v * self.momentum
                else:
                    # 标准动量: param = param - lr * new_v
                    update = new_v
                
                # 参数更新: param = param - lr * update
                lr_update = update * self.lr
                param_updated = param - lr_update
                
                # 更新参数和动量缓冲区
                param.data = param_updated.data
                self.v[i].data = new_v.data
            else:
                raise NotImplementedError("SGD optimizer is only implemented for GPU parameters.")
    
    def __repr__(self):
        return (f"SGDOptimizer(lr={self.lr}, momentum={self.momentum}, "
                f"dampening={self.dampening}, weight_decay={self.weight_decay}, "
                f"nesterov={self.nesterov})")

# AdamW优化器
class AdamWOptimizer:
    def __init__(self, model, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01):
        self.model = model
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.t = 0
        
        # 初始化一阶矩和二阶矩
        self.m = []
        self.v = []
        parameters = model.trainable_parameters()
        for param in parameters:
            self.m.append(TensorNode(param.shape, device=param.device, requires_grad=False))
            self.v.append(TensorNode(param.shape, device=param.device, requires_grad=False))
            zero_array = np.zeros(param.shape, dtype=np.float32)
            self.m[-1].from_numpy(zero_array)
            self.v[-1].from_numpy(zero_array)
    
    def step(self):
        self.t += 1
        parameters = self.model.trainable_parameters()
        
        for i, param in enumerate(parameters):
            if param.grad is None:
                continue
            grad = param.grad
            if param.device == "gpu":
                # 计算一阶矩估计: m = beta1 * m + (1 - beta1) * grad
                m_scaled = self.m[i] * self.beta1
                grad_scaled = grad * (1 - self.beta1)
                new_m = m_scaled + grad_scaled
                
                # 计算二阶矩估计: v = beta2 * v + (1 - beta2) * grad^2
                grad_squared = grad * grad
                v_scaled = self.v[i] * self.beta2
                grad_squared_scaled = grad_squared * (1 - self.beta2)
                new_v = v_scaled + grad_squared_scaled
                
                # 偏差修正
                beta1_pow_t = self.beta1 ** self.t
                beta2_pow_t = self.beta2 ** self.t
                
                # m_hat = m / (1 - beta1^t)
                m_hat = new_m * (1.0 / (1 - beta1_pow_t))
                
                # v_hat = v / (1 - beta2^t)
                v_hat = new_v * (1.0 / (1 - beta2_pow_t))
                
                # 计算 sqrt(v_hat) + epsilon
                v_hat_data = v_hat.realize_cached_data()
                sqrt_v_hat_data = tt.sqrt(v_hat_data)
                epsilon_tensor_data = tt.Tensor(list(sqrt_v_hat_data.shape), sqrt_v_hat_data.device)
                tt.fill(epsilon_tensor_data, self.epsilon)
                sqrt_v_hat_plus_eps_data = tt.add(sqrt_v_hat_data, epsilon_tensor_data)
                epsilon_tensor = TensorNode(sqrt_v_hat_plus_eps_data, requires_grad=False)
                
                # 计算 Adam 更新: param - lr * m_hat / (sqrt(v_hat) + epsilon)
                m_hat_div = m_hat / epsilon_tensor
                lr_m_hat_div = m_hat_div * self.lr
                param_updated = param - lr_m_hat_div
                
                # 应用解耦的权重衰减: param = param - lr * weight_decay * param
                weight_decay_term = param * (self.lr * self.weight_decay)
                param_final = param_updated - weight_decay_term
                
                # 更新参数和矩估计
                param.data = param_final.data
                self.m[i].data = new_m.data
                self.v[i].data = new_v.data
            else:
                raise NotImplementedError("AdamW optimizer is only implemented for GPU parameters.")
    
    def __repr__(self):
        return (f"AdamWOptimizer(lr={self.lr}, beta1={self.beta1}, beta2={self.beta2}, "
                f"epsilon={self.epsilon}, weight_decay={self.weight_decay})")
