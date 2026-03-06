#include <memory>
#include <vector>
#include <string>
#include <cmath>
#include <iostream>
#include <pybind11/numpy.h>

// ==============================Tensor类==============================

// 自定义删除器用于释放GPU内存
struct CudaDeleter {
    void operator()(float* ptr) const {
        if (ptr) {
            cudaFree(ptr);
        }
    }
};

class Tensor {
private:
    std::shared_ptr<float[]> cpu_data;
    std::shared_ptr<float> gpu_data;

    void allocate_cpu(int size) {
        cpu_data = std::shared_ptr<float[]>(new float[size]);
        gpu_data.reset();
        device = "cpu";
    }

    void allocate_gpu(int size) {
        float* raw_ptr = nullptr;
        cudaMalloc((void**)&raw_ptr, size * sizeof(float));
        gpu_data = std::shared_ptr<float>(raw_ptr, CudaDeleter());
        cpu_data.reset();
        device = "gpu";
    }
    
    int num_elements() const {
        int total = 1;
        for (int dim : shape) {
            total *= dim;
        }
        return total;
    }

public:
    std::vector<int> shape; // 使用vector，用{...}初始化
    std::vector<int> stride;
    std::string dtype; // 目前固定为"float32"
    std::string device; // "cpu" or "gpu"
    int total_len; // 元素总数

    // 构造函数和析构函数
    Tensor(std::vector<int> Shape, std::string Device, std::string Dtype = "float32");
    ~Tensor() = default; // 智能指针自动释放内存

    // api函数
    float* get_cpudata();
    float* get_gpudata();
    Tensor cpu() const;
    Tensor gpu() const;
    void set_data(const std::vector<float>& data);
    void print_data() const;
    void from_numpy(const pybind11::array_t<float>& arr);
    pybind11::array_t<float> to_numpy() const;
};

// =============================Tensor类方法实现==============================

// 获取数据指针，对于shared_ptr，使用.get()获取原始指针
float* Tensor::get_cpudata() { return (device == "cpu") ? cpu_data.get() : nullptr; }
float* Tensor::get_gpudata() { return (device == "gpu") ? gpu_data.get() : nullptr; }

// 构造函数
Tensor::Tensor(std::vector<int> Shape, std::string Device, std::string Dtype) : shape(Shape), dtype(Dtype), device(Device) {
    total_len = num_elements();

    if (Device == "cpu") {
        allocate_cpu(total_len);
        std::fill_n(cpu_data.get(), total_len, 0.0f); // 初始化数据全为0
    } else if (Device == "gpu") {
        allocate_gpu(total_len);
        cudaMemset(gpu_data.get(), 0, total_len * sizeof(float));
    } else {
        throw std::invalid_argument("Device must be 'cpu' or 'gpu'");
    }

    int dim_len = shape.size();
    stride.resize(dim_len);

    // 从后往前计算stride
    for (int i = dim_len - 1; i >= 0; i--) {
        if (i == dim_len - 1) {
            stride[i] = 1;
        } else {
            stride[i] = stride[i + 1] * shape[i + 1];
        }
    }
}

// 将内存分配到cpu
Tensor Tensor::cpu() const {
    if (device == "cpu") {
        return *this; // 已经在CPU上，直接返回副本
    }

    // 如果CPU上没数据，说明是从GPU传到CPU
    Tensor result(shape, "cpu", dtype);
    cudaMemcpy(result.cpu_data.get(), gpu_data.get(), 
                total_len * sizeof(float), cudaMemcpyDeviceToHost);
    return result;
}

// 将内存分配到gpu
Tensor Tensor::gpu() const {
    if (device == "gpu") {
        return *this;
    }
    
    Tensor result(shape, "gpu", dtype);
    cudaMemcpy(result.gpu_data.get(), cpu_data.get(), 
                total_len * sizeof(float), cudaMemcpyHostToDevice);
    return result;
}

// 使用一维vector初始化
void Tensor::set_data(const std::vector<float>& data) {
    if (device != "cpu") {
        throw std::runtime_error("set_data can only be used on CPU tensors");
    }
    
    if (data.size() != static_cast<size_t>(total_len)) {
        throw std::runtime_error("Input data size does not match tensor shape");
    }
    
    std::copy(data.begin(), data.end(), cpu_data.get());
}

// 打印数据
void Tensor::print_data() const {
    // 确保数据在CPU上
    if (device != "cpu") {
        Tensor cpu_tensor = this->cpu();
        cpu_tensor.print_data();
        return;
    }
    
    std::cout << "Tensor shape: [";
    for (size_t i = 0; i < shape.size(); ++i) {
        std::cout << shape[i];
        if (i < shape.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    std::cout << "Data: [";
    for (int i = 0; i < total_len; ++i) {
        std::cout << cpu_data.get()[i];
        if (i < total_len - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
}

// 从numpy数组初始化Tensor
void Tensor::from_numpy(const pybind11::array_t<float>& arr) {
    // 获取numpy数组的信息
    pybind11::buffer_info buf_info = arr.request();
    
    // 检查数据类型
    if (buf_info.format != pybind11::format_descriptor<float>::format()) {
        throw std::runtime_error("Only float32 numpy arrays are supported");
    }
    
    // 检查维度
    std::vector<int> new_shape;
    for (size_t i = 0; i < buf_info.ndim; ++i) {
        new_shape.push_back(static_cast<int>(buf_info.shape[i]));
    }
    
    // 如果形状不匹配，重新分配内存
    if (new_shape != shape) {
        shape = new_shape;
        total_len = num_elements();
        
        if (device == "cpu") {
            allocate_cpu(total_len);
        } else {
            allocate_gpu(total_len);
        }
        
        // 重新计算stride
        int dim_len = shape.size();
        stride.resize(dim_len);
        for (int i = dim_len - 1; i >= 0; i--) {
            if (i == dim_len - 1) {
                stride[i] = 1;
            } else {
                stride[i] = stride[i + 1] * shape[i + 1];
            }
        }
    }
    
    // 将数据复制到Tensor中
    if (device == "cpu") {
        std::copy(static_cast<const float*>(buf_info.ptr),
                  static_cast<const float*>(buf_info.ptr) + total_len,
                  cpu_data.get());
    } else {
        // 如果Tensor在GPU上，先将数据复制到临时CPU Tensor，再转到GPU
        Tensor temp_cpu(shape, "cpu", dtype);
        std::copy(static_cast<const float*>(buf_info.ptr),
                  static_cast<const float*>(buf_info.ptr) + total_len,
                  temp_cpu.cpu_data.get());
        
        Tensor temp_gpu = temp_cpu.gpu();
        cudaMemcpy(gpu_data.get(), temp_gpu.get_gpudata(),
                   total_len * sizeof(float), cudaMemcpyDeviceToDevice);
    }
}

// 将Tensor转换为numpy数组
pybind11::array_t<float> Tensor::to_numpy() const {
    // 确保数据在CPU上
    Tensor cpu_tensor = this->cpu();
    
    // 创建numpy数组
    auto result = pybind11::array_t<float>(shape);
    pybind11::buffer_info buf_info = result.request();
    
    // 将数据复制到numpy数组中
    std::copy(cpu_tensor.cpu_data.get(),
              cpu_tensor.cpu_data.get() + total_len,
              static_cast<float*>(buf_info.ptr));
    
    return result;
}

// ==============================基本运算==============================

// 逐元素乘法
__global__ void elementwise_mul_kernel(float* a, float* b, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = a[i] * b[i];
    }
}

// 逐元素加法
__global__ void elementwise_add_kernel(float* a, float* b, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = a[i] + b[i];
    }
}

// 逐元素减法
__global__ void elementwise_sub_kernel(float* a, float* b, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = a[i] - b[i];
    }
}

// 逐元素除法
__global__ void elementwise_div_kernel(float* a, float* b, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = a[i] / b[i];
    }
}

// 标量乘法
__global__ void scalar_mul_kernel(float* a, float scalar, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = a[i] * scalar;
    }
}

// 平方
__global__ void square_kernel(float* a, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = a[i] * a[i];
    }
}

// 平方根
__global__ void sqrt_kernel(float* a, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = sqrtf(a[i]);
    }
}

// 填充值
__global__ void fill_kernel(float* out, float value, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = value;
    }
}

// ==============================神经网络层==============================

// relu函数
__global__ void relu_kernel(float* in, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = in[i] > 0 ? in[i] : 0;
    }
}

__global__ void relu_backward_kernel(float* in, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = in[i] > 0 ? 1 : 0;
    }
}

Tensor relu(Tensor& input) {
    if (input.device == "cpu") {
        Tensor result(input.shape, "cpu", input.dtype);
        std::vector<float> result_data(input.total_len);
        for (int i = 0; i < input.total_len; i++)
            result_data[i] = std::max(0.0f, input.get_cpudata()[i]);
        result.set_data(result_data);
        return result;
    } else if (input.device == "gpu") {
        Tensor result(input.shape, "gpu", input.dtype);
        int threads = 256;
        int blocks = (input.total_len + threads - 1) / threads;
        relu_kernel<<<blocks, threads>>>(input.get_gpudata(), result.get_gpudata(), input.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

Tensor relu_backward(Tensor& input) {
    if (input.device == "cpu") {
        Tensor result(input.shape, "cpu", input.dtype);
        std::vector<float> result_data(input.total_len);
        for (int i = 0; i < input.total_len; i++)
            result_data[i] = input.get_cpudata()[i] > 0 ? 1.0f : 0.0f;
        result.set_data(result_data);
        return result;
    } else if (input.device == "gpu") {
        Tensor result(input.shape, "gpu", input.dtype);
        int threads = 256;
        int blocks = (input.total_len + threads - 1) / threads;
        relu_backward_kernel<<<blocks, threads>>>(input.get_gpudata(), result.get_gpudata(), input.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// sigmoid函数
__global__ void sigmoid_kernel(float* in, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = 1 / (1 + std::expf(-in[i]));
    }
}

__global__ void sigmoid_backward_kernel(float* in, float* out, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x) {
        out[i] = std::expf(-in[i]) / (1 + std::expf(-in[i])) / (1 + std::expf(-in[i]));
    }
}

Tensor sigmoid(Tensor& input) {
    if (input.device == "cpu") {
        Tensor result(input.shape, "cpu", input.dtype);
        std::vector<float> result_data(input.total_len);
        for (int i = 0; i < input.total_len; i++)
            result_data[i] = 1 / (1 + std::expf(-input.get_cpudata()[i])); // exp是double，expf是float
        result.set_data(result_data);
        return result;
    } else if (input.device == "gpu") {
        Tensor result(input.shape, "gpu", input.dtype);
        int threads = 256;
        int blocks = (input.total_len + threads - 1) / threads;
        sigmoid_kernel<<<blocks, threads>>>(input.get_gpudata(), result.get_gpudata(), input.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

Tensor sigmoid_backward(Tensor& input) {
    if (input.device == "cpu") {
        Tensor result(input.shape, "cpu", input.dtype);
        std::vector<float> result_data(input.total_len);
        for (int i = 0; i < input.total_len; i++) {
            float y = 1 / (1 + std::expf(-input.get_cpudata()[i]));
            result_data[i] = y * (1 - y);
        }
        result.set_data(result_data);
        return result;
    } else if (input.device == "gpu") {
        Tensor result(input.shape, "gpu", input.dtype);
        int threads = 256;
        int blocks = (input.total_len + threads - 1) / threads;
        sigmoid_backward_kernel<<<blocks, threads>>>(input.get_gpudata(), result.get_gpudata(), input.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// ==============================基本运算包装函数==============================

// 逐元素乘法
Tensor multiply(Tensor& a, Tensor& b) {
    if (a.total_len != b.total_len) {
        throw std::runtime_error("Tensors must have the same number of elements for elementwise multiplication");
    }
    
    if (a.device != b.device) {
        throw std::runtime_error("Tensors must be on the same device for elementwise multiplication");
    }
    
    if (a.device == "cpu") {
        Tensor result(a.shape, "cpu", a.dtype);
        std::vector<float> result_data(a.total_len);
        for (int i = 0; i < a.total_len; i++) {
            result_data[i] = a.get_cpudata()[i] * b.get_cpudata()[i];
        }
        result.set_data(result_data);
        return result;
    } else if (a.device == "gpu") {
        Tensor result(a.shape, "gpu", a.dtype);
        int threads = 256;
        int blocks = (a.total_len + threads - 1) / threads;
        elementwise_mul_kernel<<<blocks, threads>>>(a.get_gpudata(), b.get_gpudata(), result.get_gpudata(), a.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// 逐元素加法
Tensor add(Tensor& a, Tensor& b) {
    if (a.total_len != b.total_len) {
        throw std::runtime_error("Tensors must have the same number of elements for elementwise addition");
    }
    
    if (a.device != b.device) {
        throw std::runtime_error("Tensors must be on the same device for elementwise addition");
    }
    
    if (a.device == "cpu") {
        Tensor result(a.shape, "cpu", a.dtype);
        std::vector<float> result_data(a.total_len);
        for (int i = 0; i < a.total_len; i++) {
            result_data[i] = a.get_cpudata()[i] + b.get_cpudata()[i];
        }
        result.set_data(result_data);
        return result;
    } else if (a.device == "gpu") {
        Tensor result(a.shape, "gpu", a.dtype);
        int threads = 256;
        int blocks = (a.total_len + threads - 1) / threads;
        elementwise_add_kernel<<<blocks, threads>>>(a.get_gpudata(), b.get_gpudata(), result.get_gpudata(), a.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// 标量乘法
Tensor scalar_multiply(Tensor& a, float scalar) {
    if (a.device == "cpu") {
        Tensor result(a.shape, "cpu", a.dtype);
        std::vector<float> result_data(a.total_len);
        for (int i = 0; i < a.total_len; i++) {
            result_data[i] = a.get_cpudata()[i] * scalar;
        }
        result.set_data(result_data);
        return result;
    } else if (a.device == "gpu") {
        Tensor result(a.shape, "gpu", a.dtype);
        int threads = 256;
        int blocks = (a.total_len + threads - 1) / threads;
        scalar_mul_kernel<<<blocks, threads>>>(a.get_gpudata(), scalar, result.get_gpudata(), a.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// 平方
Tensor square(Tensor& a) {
    if (a.device == "cpu") {
        Tensor result(a.shape, "cpu", a.dtype);
        std::vector<float> result_data(a.total_len);
        for (int i = 0; i < a.total_len; i++) {
            result_data[i] = a.get_cpudata()[i] * a.get_cpudata()[i];
        }
        result.set_data(result_data);
        return result;
    } else if (a.device == "gpu") {
        Tensor result(a.shape, "gpu", a.dtype);
        int threads = 256;
        int blocks = (a.total_len + threads - 1) / threads;
        square_kernel<<<blocks, threads>>>(a.get_gpudata(), result.get_gpudata(), a.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// 平方根
Tensor sqrt_tensor(Tensor& a) {
    if (a.device == "cpu") {
        Tensor result(a.shape, "cpu", a.dtype);
        std::vector<float> result_data(a.total_len);
        for (int i = 0; i < a.total_len; i++) {
            result_data[i] = std::sqrt(a.get_cpudata()[i]);
        }
        result.set_data(result_data);
        return result;
    } else if (a.device == "gpu") {
        Tensor result(a.shape, "gpu", a.dtype);
        int threads = 256;
        int blocks = (a.total_len + threads - 1) / threads;
        sqrt_kernel<<<blocks, threads>>>(a.get_gpudata(), result.get_gpudata(), a.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// 填充张量
void fill(Tensor& a, float value) {
    if (a.device == "cpu") {
        std::fill(a.get_cpudata(), a.get_cpudata() + a.total_len, value);
    } else if (a.device == "gpu") {
        int threads = 256;
        int blocks = (a.total_len + threads - 1) / threads;
        fill_kernel<<<blocks, threads>>>(a.get_gpudata(), value, a.total_len);
        cudaDeviceSynchronize();
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// 逐元素减法
Tensor subtract(Tensor& a, Tensor& b) {
    if (a.total_len != b.total_len) {
        throw std::runtime_error("Tensors must have the same number of elements for elementwise subtraction");
    }
    
    if (a.device != b.device) {
        throw std::runtime_error("Tensors must be on the same device for elementwise subtraction");
    }
    
    if (a.device == "cpu") {
        Tensor result(a.shape, "cpu", a.dtype);
        std::vector<float> result_data(a.total_len);
        for (int i = 0; i < a.total_len; i++) {
            result_data[i] = a.get_cpudata()[i] - b.get_cpudata()[i];
        }
        result.set_data(result_data);
        return result;
    } else if (a.device == "gpu") {
        Tensor result(a.shape, "gpu", a.dtype);
        int threads = 256;
        int blocks = (a.total_len + threads - 1) / threads;
        elementwise_sub_kernel<<<blocks, threads>>>(a.get_gpudata(), b.get_gpudata(), result.get_gpudata(), a.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// 逐元素除法
Tensor divide(Tensor& a, Tensor& b) {
    if (a.total_len != b.total_len) {
        throw std::runtime_error("Tensors must have the same number of elements for elementwise division");
    }
    
    if (a.device != b.device) {
        throw std::runtime_error("Tensors must be on the same device for elementwise division");
    }
    
    if (a.device == "cpu") {
        Tensor result(a.shape, "cpu", a.dtype);
        std::vector<float> result_data(a.total_len);
        for (int i = 0; i < a.total_len; i++) {
            result_data[i] = a.get_cpudata()[i] / b.get_cpudata()[i];
        }
        result.set_data(result_data);
        return result;
    } else if (a.device == "gpu") {
        Tensor result(a.shape, "gpu", a.dtype);
        int threads = 256;
        int blocks = (a.total_len + threads - 1) / threads;
        elementwise_div_kernel<<<blocks, threads>>>(a.get_gpudata(), b.get_gpudata(), result.get_gpudata(), a.total_len);
        cudaDeviceSynchronize();
        return result;
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// copy_to函数：将数据从源tensor复制到目标tensor（设备到设备）
void copy_to(Tensor& src, Tensor& dst) {
    if (src.total_len != dst.total_len) {
        throw std::runtime_error("Source and destination tensors must have the same number of elements");
    }
    
    if (src.device != dst.device) {
        throw std::runtime_error("Source and destination tensors must be on the same device");
    }
    
    if (src.device == "cpu") {
        std::copy(src.get_cpudata(), src.get_cpudata() + src.total_len, dst.get_cpudata());
    } else if (src.device == "gpu") {
        cudaMemcpy(dst.get_gpudata(), src.get_gpudata(), src.total_len * sizeof(float), cudaMemcpyDeviceToDevice);
    } else {
        throw std::runtime_error("Unknown device type");
    }
}

// reshape操作
Tensor reshape(Tensor& a, std::vector<int> new_shape) {
    // 检查新形状的元素总数是否与原形状相同
    int new_total = 1;
    for (int dim : new_shape) {
        new_total *= dim;
    }
    
    if (new_total != a.total_len) {
        throw std::runtime_error("New shape must have the same total number of elements");
    }
    
    // 创建新tensor，共享相同的数据
    Tensor result(new_shape, a.device, a.dtype);
    
    if (a.device == "cpu") {
        std::copy(a.get_cpudata(), a.get_cpudata() + a.total_len, result.get_cpudata());
    } else if (a.device == "gpu") {
        cudaMemcpy(result.get_gpudata(), a.get_gpudata(), a.total_len * sizeof(float), cudaMemcpyDeviceToDevice);
    }
    
    return result;
}

// =============================Pybind11绑定==============================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;

PYBIND11_MODULE(MyTensor, m) {
    py::class_<Tensor, std::shared_ptr<Tensor>>(m, "Tensor")
        .def(py::init<std::vector<int>, std::string, std::string>(), 
             py::arg("shape"), py::arg("device"), py::arg("dtype") = "float32")
        .def("get_cpudata", [](Tensor &t) {
            return reinterpret_cast<uintptr_t>(t.get_cpudata());
        })
        .def("get_gpudata", [](Tensor &t) {
            return reinterpret_cast<uintptr_t>(t.get_gpudata());
        })
        .def("cpu", &Tensor::cpu)
        .def("gpu", &Tensor::gpu)
        .def("set_data", &Tensor::set_data)
        .def("from_numpy", &Tensor::from_numpy)
        .def("to_numpy", &Tensor::to_numpy)
        .def("print_data", &Tensor::print_data)
        .def_readonly("shape", &Tensor::shape)
        .def_readonly("stride", &Tensor::stride)
        .def_readonly("dtype", &Tensor::dtype)
        .def_readonly("device", &Tensor::device)
        .def_readonly("total_len", &Tensor::total_len);
    
    m.def("relu", &relu, py::arg("input"));
    m.def("relu_backward", &relu_backward, py::arg("input"));
    m.def("sigmoid", &sigmoid, py::arg("input"));
    m.def("sigmoid_backward", &sigmoid_backward, py::arg("input"));
    
    m.def("multiply", &multiply, py::arg("a"), py::arg("b"), "Element-wise multiplication of two tensors");
    m.def("add", &add, py::arg("a"), py::arg("b"), "Element-wise addition of two tensors");
    m.def("subtract", &subtract, py::arg("a"), py::arg("b"), "Element-wise subtraction of two tensors");
    m.def("divide", &divide, py::arg("a"), py::arg("b"), "Element-wise division of two tensors");
    m.def("scalar_multiply", &scalar_multiply, py::arg("a"), py::arg("scalar"), "Multiply tensor by scalar");
    m.def("square", &square, py::arg("a"), "Element-wise square of tensor");
    m.def("sqrt", &sqrt_tensor, py::arg("a"), "Element-wise square root of tensor");
    m.def("reshape", &reshape, py::arg("a"), py::arg("new_shape"), "Reshape tensor to new shape");
    m.def("copy_to", &copy_to, py::arg("src"), py::arg("dst"), "Copy data from source tensor to destination tensor (device-to-device)");
    m.def("fill", &fill, py::arg("a"), py::arg("value"), "Fill tensor with value");
}
