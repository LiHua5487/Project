import sys
import ctypes
import numpy as np
from typing import List, Optional, Tuple, Union

dll_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64\cublas64_13.dll"
ctypes.CDLL(dll_path)
try:
    import MyTensor as tt
    import MyGo as go
except ImportError as e:
    print(f"Error importing custom modules: {e}")
    print("Make sure MyTensor and MyGo are properly compiled")
    sys.exit(1)

TENSOR_COUNTER = 0

# =============== 基类定义 ================

# 操作符基类
class Op:
    def __call__(self, *args):
        raise NotImplementedError()

    def compute(self, *args: Tuple['TensorNode']) -> 'TensorNode':
        """
        前向过程的虚函数，返回 TensorNode 类型
        """
        raise NotImplementedError()

    def gradient(
        self, out_grad: 'TensorNode', node: 'TensorNode'
    ) -> Union['TensorNode', Tuple['TensorNode']]:
        """
        计算梯度的虚函数
        """
        raise NotImplementedError()

    def gradient_as_tuple(self, out_grad: 'TensorNode', node: 'TensorNode') -> Tuple['TensorNode']:
        """
        使计算的梯度以 tuple 类型返回
        """
        output = self.gradient(out_grad, node)
        if isinstance(output, tuple):
            return output
        elif isinstance(output, list):
            return tuple(output)
        else:
            return (output,)

# 计算图节点基类
class Value:
    op: Optional[Op] # 该节点的操作符
    inputs: List['Value'] # 输入节点列表
    cached_data: 'tt.Tensor' # 节点计算结果（底层数据）
    requires_grad: bool # 是否需要计算梯度

    def realize_cached_data(self) -> 'tt.Tensor':
        """
        使用 cached_data 防止动态计算时重复计算，返回 tt.Tensor 类型
        """
        if self.cached_data is not None:
            return self.cached_data
        # 递归计算输入
        result_node = self.op.compute(*self.inputs)
        # op.compute 返回 TensorNode，需要获取其底层的 tt.Tensor
        self.cached_data = result_node.realize_cached_data()
        return self.cached_data

    def is_leaf(self):
        return self.op is None

    def __del__(self):
        """
        析构函数，释放时将计数器-1
        """
        global TENSOR_COUNTER
        TENSOR_COUNTER -= 1

    def _init(
        self,
        op,
        inputs,
        *,
        num_outputs: int = 1,
        cached_data: 'tt.Tensor' = None,
        requires_grad: Optional[bool] = None
    ):
        """
        初始化函数，与 __init__ 不同，需显示调用
        """
        global TENSOR_COUNTER
        TENSOR_COUNTER += 1
        if requires_grad is None:
            requires_grad = any(x.requires_grad for x in inputs)
        self.op = op
        self.inputs = inputs
        self.num_outputs = num_outputs
        self.cached_data = cached_data
        self.requires_grad = requires_grad
        self.grad = None

    @classmethod
    def make_const(cls, data: 'tt.Tensor', *, requires_grad=False):
        """
        创建常量节点
        """
        value = cls.__new__(cls)
        value._init(
            None,
            [],
            cached_data=data,
            requires_grad=requires_grad,
        )
        return value

    @classmethod
    def make_from_op(cls, op: Op, inputs: List['Value']):
        """
        通过操作符创建节点
        """
        value = cls.__new__(cls)
        value._init(op, inputs)

        if not value.requires_grad:
            return value.detach()
        value.realize_cached_data()
        return value

    def detach(self):
        """
        返回一个不需要梯度的副本
        """
        return Value.make_const(self.realize_cached_data(), requires_grad=False)

# ================ 基础运算操作符 ================

class TensorOp(Op):
    def __call__(self, *args):
        """
        使得类实例能像函数一样被调用，返回 TensorNode 类型
        """
        return TensorNode.make_from_op(self, args)

class EWiseAdd(TensorOp):
    """逐元素加法"""
    def compute(self, a: 'TensorNode', b: 'TensorNode') -> 'TensorNode':
        a_data = a.realize_cached_data()
        b_data = b.realize_cached_data()
        result = tt.add(a_data, b_data)
        return TensorNode(result)

    def gradient(self, out_grad: 'TensorNode', node: 'TensorNode'):
        return out_grad, out_grad

class AddScalar(TensorOp):
    """加标量"""
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: 'TensorNode') -> 'TensorNode':
        a_data = a.realize_cached_data()
        # 创建与 a 形状相同的标量张量
        scalar_tensor = tt.Tensor(list(a_data.shape), a_data.device)
        tt.fill(scalar_tensor, self.scalar)
        result = tt.add(a_data, scalar_tensor)
        return TensorNode(result)

    def gradient(self, out_grad: 'TensorNode', node: 'TensorNode'):
        return out_grad

class EWiseMul(TensorOp):
    """逐元素乘法"""
    def compute(self, a: 'TensorNode', b: 'TensorNode') -> 'TensorNode':
        a_data = a.realize_cached_data()
        b_data = b.realize_cached_data()
        result = tt.multiply(a_data, b_data)
        return TensorNode(result)

    def gradient(self, out_grad: 'TensorNode', node: 'TensorNode'):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs

class MulScalar(TensorOp):
    """乘标量"""
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: 'TensorNode') -> 'TensorNode':
        a_data = a.realize_cached_data()
        result = tt.scalar_multiply(a_data, self.scalar)
        return TensorNode(result)

    def gradient(self, out_grad: 'TensorNode', node: 'TensorNode'):
        return (out_grad * self.scalar,)

class EWiseDiv(TensorOp):
    """逐元素除法"""
    def compute(self, a: 'TensorNode', b: 'TensorNode') -> 'TensorNode':
        a_data = a.realize_cached_data()
        b_data = b.realize_cached_data()
        result = tt.divide(a_data, b_data)
        return TensorNode(result)

    def gradient(self, out_grad: 'TensorNode', node: 'TensorNode'):
        a, b = node.inputs
        grad_a = out_grad / b
        grad_b = -out_grad * a / (b * b)
        return grad_a, grad_b

class DivScalar(TensorOp):
    """除标量"""
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: 'TensorNode') -> 'TensorNode':
        a_data = a.realize_cached_data()
        # 使用 scalar_multiply 实现除法（乘以倒数）
        result = tt.scalar_multiply(a_data, 1.0 / self.scalar)
        return TensorNode(result)

    def gradient(self, out_grad: 'TensorNode', node: 'TensorNode'):
        return out_grad / self.scalar

class Negate(TensorOp):
    """取负"""
    def compute(self, a: 'TensorNode') -> 'TensorNode':
        a_data = a.realize_cached_data()
        # 负号相当于乘以 -1
        result = tt.scalar_multiply(a_data, -1.0)
        return TensorNode(result)

    def gradient(self, out_grad: 'TensorNode', node: 'TensorNode'):
        return -out_grad

class Reshape(TensorOp):
    """重塑形状"""
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a: 'TensorNode') -> 'TensorNode':
        a_data = a.realize_cached_data()
        result = tt.reshape(a_data, list(self.shape))
        return TensorNode(result)

    def gradient(self, out_grad: 'TensorNode', node: 'TensorNode'):
        a = node.inputs[0]
        return reshape(out_grad, a.shape)

class ReLU(TensorOp):
    """ReLU 激活函数"""
    def compute(self, a: 'TensorNode') -> 'TensorNode':
        a_data = a.realize_cached_data()
        result = tt.relu(a_data)
        return TensorNode(result)

    def gradient(self, out_grad: 'TensorNode', node: 'TensorNode'):
        a = node.inputs[0]
        mask = tt.relu_backward(a.realize_cached_data())
        # mask 是 0/1 张量，需要转换为 TensorNode
        mask_tensor = TensorNode(mask, requires_grad=False)
        return out_grad * mask_tensor

# ================ TensorNode 类 ================

class TensorNode(Value):
    """
    计算图节点类，封装 tt.Tensor 并支持计算图构建
    """
    grad: 'TensorNode'

    def __init__(
        self,
        array,  # 可以是 numpy 数组、列表、形状，或 tt.Tensor
        *,
        device: Optional[str] = None,
        dtype=None,  # 未使用，保留接口
        requires_grad=True,
        **kwargs
    ):
        if isinstance(array, TensorNode):
            # 如果已经是 TensorNode，则共享底层数据
            if device is None:
                device = array.device
            if dtype is None:
                dtype = array.dtype
            if device == array.device:
                cached_data = array.realize_cached_data()
            else:
                # 设备转换
                if device == "gpu":
                    cached_data = array.gpu()
                else:
                    cached_data = array.cpu()
        elif isinstance(array, tt.Tensor):
            # 直接使用 tt.Tensor
            cached_data = array
        else:
            # 假设 array 是形状（list/tuple）或数据
            if isinstance(array, (list, tuple)) and all(isinstance(x, int) for x in array):
                shape = list(array)
                if device is None:
                    device = "gpu" # 默认使用 GPU
                cached_data = tt.Tensor(shape, device)
            else:
                if device is None:
                    device = "gpu"
                # 先创建 numpy 数组，再通过 from_numpy 加载
                np_array = np.array(array, dtype=np.float32)
                cached_data = tt.Tensor(list(np_array.shape), device)
                cached_data.from_numpy(np_array)

        self._init(
            None,
            [],
            cached_data=cached_data,
            requires_grad=requires_grad,
        )

    @staticmethod
    def make_from_op(op: Op, inputs: List['TensorNode']):
        tensor = TensorNode.__new__(TensorNode)
        tensor._init(op, inputs)
        if not tensor.requires_grad:
            return tensor.detach()
        tensor.realize_cached_data()
        return tensor

    @staticmethod
    def make_const(data, requires_grad=False):
        if isinstance(data, TensorNode):
            data = data.realize_cached_data()
        elif not isinstance(data, tt.Tensor):
            # 转换为 tt.Tensor
            np_array = np.array(data, dtype=np.float32)
            tensor = tt.Tensor(list(np_array.shape), "gpu")
            tensor.from_numpy(np_array)
            data = tensor
        tensor = TensorNode.__new__(TensorNode)
        tensor._init(
            None,
            [],
            cached_data=data,
            requires_grad=requires_grad,
        )
        return tensor

    @property
    def data(self):
        """
        获取底层数据，不带梯度信息
        """
        return self.detach()

    @data.setter
    def data(self, value):
        """
        设置底层数据
        """
        assert isinstance(value, TensorNode)
        assert value.shape == self.shape
        self.cached_data = value.realize_cached_data()

    def detach(self):
        return TensorNode.make_const(self.realize_cached_data())

    @property
    def shape(self):
        return self.realize_cached_data().shape

    @property
    def dtype(self):
        return self.realize_cached_data().dtype

    @property
    def device(self):
        return self.realize_cached_data().device

    def cpu(self):
        """转换为 CPU tensor"""
        return TensorNode(self.realize_cached_data().cpu())

    def gpu(self):
        """转换为 GPU tensor"""
        return TensorNode(self.realize_cached_data().gpu())

    def backward(self, out_grad=None):
        if out_grad is None:
            # 创建全1梯度，形状相同
            ones = tt.Tensor(list(self.shape), self.device)
            tt.fill(ones, 1.0)
            out_grad = TensorNode(ones, requires_grad=False)
        compute_gradient_of_variables(self, out_grad)

    def __repr__(self):
        return f"TensorNode(shape={self.shape}, device={self.device}, requires_grad={self.requires_grad})"

    def __str__(self):
        return self.realize_cached_data().__str__()

    def numpy(self):
        """将底层数据转换为 numpy 数组"""
        return self.realize_cached_data().to_numpy()

    def from_numpy(self, array):
        """用 numpy 数组的数据替换底层数据"""
        import numpy as np
        np_array = np.array(array, dtype=np.float32)
        if self.cached_data is None:
            self.cached_data = tt.Tensor(list(np_array.shape), self.device)
        else:
            # 确保形状匹配
            if list(np_array.shape) != self.shape:
                raise ValueError(f"Shape mismatch: expected {self.shape}, got {np_array.shape}")
        self.cached_data.from_numpy(np_array)

    # 运算符重载
    def __add__(self, other):
        if isinstance(other, TensorNode):
            return EWiseAdd()(self, other)
        else:
            return AddScalar(other)(self)

    def __mul__(self, other):
        if isinstance(other, TensorNode):
            return EWiseMul()(self, other)
        else:
            return MulScalar(other)(self)

    def __pow__(self, other):
        raise NotImplementedError("Power operation not supported by MyTensor")

    def __sub__(self, other):
        if isinstance(other, TensorNode):
            return EWiseAdd()(self, Negate()(other))
        else:
            return AddScalar(-other)(self)

    def __truediv__(self, other):
        if isinstance(other, TensorNode):
            return EWiseDiv()(self, other)
        else:
            return DivScalar(other)(self)

    def __matmul__(self, other):
        # 矩阵乘法与全连接层差不多，这里暂不实现
        raise NotImplementedError("MatMul not directly supported, use Linear layer")

    def matmul(self, other):
        raise NotImplementedError("MatMul not directly supported, use Linear layer")

    def sum(self, axes=None):
        raise NotImplementedError("Summation not supported by MyTensor")

    def broadcast_to(self, shape):
        raise NotImplementedError("Broadcast not supported by MyTensor")

    def reshape(self, shape):
        return Reshape(shape)(self)

    def __neg__(self):
        return Negate()(self)

    def transpose(self, axes=None):
        raise NotImplementedError("Transpose not supported by MyTensor")

    __radd__ = __add__
    __rmul__ = __mul__
    __rsub__ = __sub__
    __rmatmul__ = __matmul__

# ================ 工具函数 ================

def add(a, b):
    return EWiseAdd()(a, b)

def add_scalar(a, scalar):
    return AddScalar(scalar)(a)

def multiply(a, b):
    return EWiseMul()(a, b)

def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)

def divide(a, b):
    return EWiseDiv()(a, b)

def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)

def negate(a):
    return Negate()(a)

def reshape(a, shape):
    return Reshape(shape)(a)

def relu(a):
    return ReLU()(a)

# ================ 自动微分核心函数 ================

def find_topo_sort(node_list):
    visited = set()
    topo_order = []
    for node in node_list:
        topo_sort_dfs(node, visited, topo_order)
    return topo_order

def topo_sort_dfs(node, visited, topo_order):
    if node in visited:
        return
    visited.add(node)
    for input_node in node.inputs:
        topo_sort_dfs(input_node, visited, topo_order)
    topo_order.append(node)

def compute_gradient_of_variables(output_tensor, out_grad):
    node_to_output_grads_list = {}
    node_to_output_grads_list[output_tensor] = [out_grad]
    reverse_topo_order = list(reversed(find_topo_sort([output_tensor])))
    for node in reverse_topo_order:
        grad_list = node_to_output_grads_list.get(node, [])
        if not grad_list:
            continue
        total_grad = grad_list[0]
        for grad in grad_list[1:]:
            total_grad = total_grad + grad
        node.grad = total_grad
        if node.op is None:
            continue
        input_grads = node.op.gradient_as_tuple(total_grad, node)
        for input_node, input_grad in zip(node.inputs, input_grads):
            if input_node not in node_to_output_grads_list:
                node_to_output_grads_list[input_node] = []
            node_to_output_grads_list[input_node].append(input_grad)
