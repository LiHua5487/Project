#include <memory>
#include <vector>
#include <iomanip>
#include <string>
#include <cmath>
#include <iostream>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// ==================== 辅助函数 ====================

// 打印矩阵
void print_matrix(const std::string& name, float* data, int rows, int cols) {
    std::cout << name << " (" << rows << "x" << cols << "):" << std::endl;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            std::cout << std::setw(5) << std::fixed << std::setprecision(1) 
                     << data[i + j * rows] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}

// 打印4D张量
void print_tensor_4d(const std::string& name, const float* data, int N, int C, int H, int W) {
    std::cout << name << " (" << N << "x" << C << "x" << H << "x" << W << "):" << std::endl;
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            std::cout << "- Batch " << n << " Channel " << c << " : " << std::endl;
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    int idx = n * (C * H * W) + c * (H * W) + h * W + w;
                    std::cout << std::setw(5) << std::fixed << std::setprecision(1) << data[idx] << " ";
                }
                std::cout << std::endl;
            }
            std::cout << std::endl;
        }
    }
    std::cout << std::endl;
}

// 将sgemm包装为行主序输入输出
void gemm_gpu(cublasOperation_t transa, cublasOperation_t transb,
              int m, int n, int k, float alpha, const float *A, const float *B, 
              float beta, float *C) {

    // cuBLAS 假定列主序
    int lda = (transa == CUBLAS_OP_N) ? k : m; // leading dimension 主维度
    int ldb = (transb == CUBLAS_OP_N) ? n : k;
    int ldc = n;
    
    // Create a handle for CUBLAS
    cublasHandle_t handle;
    cublasCreate(&handle);
    
    // Do the actual multiplication
    cublasSgemm(handle, transb, transa, n, m, k, &alpha, B, ldb, A, lda, &beta, C, ldc);
    
    // Destroy the handle
    cublasDestroy(handle);
}

// 生成全1向量
__global__ void set_ones(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = 1.0f;
    }
}

// im2col
__global__ void im2col_kernel(const float* input, float* output,
                                      int N, int Cin, int H, int W,
                                      int kernel_size, int stride, int padding) {
    int out_h = (H + 2 * padding - kernel_size) / stride + 1;
    int out_w = (W + 2 * padding - kernel_size) / stride + 1;
    
    // 每个线程处理X_col的一个位置
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * out_h * out_w * Cin * kernel_size * kernel_size;
    if (idx >= total_elements) return;
    
    int n = idx / (out_h * out_w * Cin * kernel_size * kernel_size);
    int remainder = idx % (out_h * out_w * Cin * kernel_size * kernel_size);
    
    int h_out = remainder / (out_w * Cin * kernel_size * kernel_size);
    remainder = remainder % (out_w * Cin * kernel_size * kernel_size);
    
    int w_out = remainder / (Cin * kernel_size * kernel_size);
    remainder = remainder % (Cin * kernel_size * kernel_size);
    
    int c = remainder / (kernel_size * kernel_size);
    remainder = remainder % (kernel_size * kernel_size);
    
    int kh = remainder / kernel_size;
    int kw = remainder % kernel_size;
    
    // 计算输入位置
    int h_in = h_out * stride - padding + kh;
    int w_in = w_out * stride - padding + kw;
    
    // 边界检查
    float value = 0.0f;
    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
        int input_idx = n * (Cin * H * W) + c * (H * W) + h_in * W + w_in;
        value = input[input_idx];
    }
    
    // 计算X_col中的位置
    int row = c * kernel_size * kernel_size + kh * kernel_size + kw;
    int col = n * out_h * out_w + h_out * out_w + w_out;
    int col_height = Cin * kernel_size * kernel_size;
    
    // 列主序存储
    output[row + col * col_height] = value;
}

// col2im
__global__ void col2im_kernel(float* col_matrix, float* im_tensor,
                             int N, int Cin, int H, int W,
                             int kernel_size, int stride, int padding,
                             int out_h, int out_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * out_h * out_w * Cin * kernel_size * kernel_size;
    
    if (idx >= total_elements) return;
    
    // 重新计算索引
    int n = idx / (out_h * out_w * Cin * kernel_size * kernel_size);
    int remainder = idx % (out_h * out_w * Cin * kernel_size * kernel_size);
    int h_out = remainder / (out_w * Cin * kernel_size * kernel_size);
    remainder = remainder % (out_w * Cin * kernel_size * kernel_size);
    int w_out = remainder / (Cin * kernel_size * kernel_size);
    remainder = remainder % (Cin * kernel_size * kernel_size);
    int c_in = remainder / (kernel_size * kernel_size);
    remainder = remainder % (kernel_size * kernel_size);
    int kh = remainder / kernel_size;
    int kw = remainder % kernel_size;
    
    // 计算输入位置
    int h_in = h_out * stride - padding + kh;
    int w_in = w_out * stride - padding + kw;
    
    // 边界检查
    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
        // 修复：正确的列主序索引计算
        int col_height = Cin * kernel_size * kernel_size;
        int col_width = N * out_h * out_w;
        
        int row = c_in * kernel_size * kernel_size + kh * kernel_size + kw;
        int col = n * out_h * out_w + h_out * out_w + w_out;
        
        // 修复：使用正确的列主序索引
        float value = col_matrix[row + col * col_height];
        
        // 使用原子加
        int im_idx = n * (Cin * H * W) + c_in * (H * W) + h_in * W + w_in;
        atomicAdd(&im_tensor[im_idx], value);
    }
}

// 卷积中展平权重矩阵
__global__ void flatten_weight_kernel(float* weight, float* weight_flat,
                                     int Cout, int Cin, int Kh, int Kw) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int K = Cin * Kh * Kw;
    
    if (idx < Cout * K) {
        int cout = idx / K;
        int k_idx = idx % K;
        
        int cin = k_idx / (Kh * Kw);
        int kh = (k_idx % (Kh * Kw)) / Kw;
        int kw = k_idx % Kw;
        
        int src_idx = cout * (Cin * Kh * Kw) + cin * (Kh * Kw) + kh * Kw + kw;
        weight_flat[idx] = weight[src_idx];
    }
}

// 将展平的权重梯度转换回原始形状
__global__ void unflatten_weight_grad_kernel(float* grad_W_flat, float* grad_weight,
                                            int Cout, int Cin, int Kh, int Kw) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int K = Cin * Kh * Kw;
    
    if (idx < Cout * K) {
        int cout = idx / K;
        int k_idx = idx % K;
        
        int cin = k_idx / (Kh * Kw);
        int kh = (k_idx % (Kh * Kw)) / Kw;
        int kw = k_idx % Kw;
        
        int dst_idx = cout * (Cin * Kh * Kw) + cin * (Kh * Kw) + kh * Kw + kw;
        grad_weight[dst_idx] = grad_W_flat[idx];
    }
}

// 恢复卷积输出形状
__global__ void reshape_output_kernel(float* d_out_temp, float* out,
                                     int N, int Cout, int out_h, int out_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * Cout * out_h * out_w;
    
    if (idx < total_elements) {
        int n = idx / (Cout * out_h * out_w);
        int remainder = idx % (Cout * out_h * out_w);
        int cout = remainder / (out_h * out_w);
        remainder = remainder % (out_h * out_w);
        int h = remainder / out_w;
        int w = remainder % out_w;
        
        // 修复：使用列主序读取，与前向传播保持一致
        int src_col = n * out_h * out_w + h * out_w + w;  // 列索引
        int row = cout;  // 行索引
        int col_width = N * out_h * out_w;
        
        out[idx] = d_out_temp[row + src_col * Cout];
    }
}

// 展平上游梯度
__global__ void reshape_grad_out_kernel(float* grad_out, float* grad_out_temp,
                                       int N, int Cout, int out_h, int out_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * Cout * out_h * out_w;
    
    if (idx < total_elements) {
        int n = idx / (Cout * out_h * out_w);
        int remainder = idx % (Cout * out_h * out_w);
        int cout = remainder / (out_h * out_w);
        remainder = remainder % (out_h * out_w);
        int h = remainder / out_w;
        int w = remainder % out_w;
        // 修复：使用列主序存储，与前向传播保持一致
        int dst_idx = n * out_h * out_w + h * out_w + w;  // 列索引
        int row = cout;  // 行索引
        int col_width = N * out_h * out_w;
        
        grad_out_temp[row + dst_idx * Cout] = grad_out[idx];
    }
}

// maxpool前向传播，这里可以用reduce进一步优化找最大值的过程
__global__ void maxpool_forward_kernel(float* in, float* out, int* mask,
                                     int N, int C, int H, int W,
                                     int kernel_size, int stride) {
    // 计算输出尺寸
    int out_h = (H - kernel_size) / stride + 1;
    int out_w = (W - kernel_size) / stride + 1;
    
    // 每个线程处理一个输出位置
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * out_h * out_w;
    
    if (idx >= total_elements) return;
    
    // 计算4D索引
    int n = idx / (C * out_h * out_w);
    int remainder = idx % (C * out_h * out_w);
    int c = remainder / (out_h * out_w);
    remainder = remainder % (out_h * out_w);
    int h_out = remainder / out_w;
    int w_out = remainder % out_w;
    
    // 计算输入窗口的起始位置
    int h_start = h_out * stride;
    int w_start = w_out * stride;
    
    // 找到窗口内的最大值
    float max_val = -FLT_MAX;
    int max_idx = 0;
    
    for (int kh = 0; kh < kernel_size; kh++) {
        for (int kw = 0; kw < kernel_size; kw++) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;
            
            if (h_in < H && w_in < W) {
                int in_idx = n * (C * H * W) + c * (H * W) + h_in * W + w_in;
                float val = in[in_idx];
                
                if (val > max_val) {
                    max_val = val;
                    max_idx = kh * kernel_size + kw;  // 窗口内的线性索引
                }
            }
        }
    }
    
    // 保存输出和mask
    int out_idx = n * (C * out_h * out_w) + c * (out_h * out_w) + h_out * out_w + w_out;
    out[out_idx] = max_val;
    mask[out_idx] = max_idx;
}

// maxpool反向传播
__global__ void maxpool_backward_kernel(float* grad_out, float* grad_in, int* mask,
                                      int N, int C, int H, int W,
                                      int kernel_size, int stride) {
    // 计算输出尺寸
    int out_h = (H - kernel_size) / stride + 1;
    int out_w = (W - kernel_size) / stride + 1;
    
    // 每个线程处理一个输出位置
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * out_h * out_w;
    
    if (idx >= total_elements) return;
    
    // 计算索引
    int n = idx / (C * out_h * out_w);
    int remainder = idx % (C * out_h * out_w);
    int c = remainder / (out_h * out_w);
    remainder = remainder % (out_h * out_w);
    int h_out = remainder / out_w;
    int w_out = remainder % out_w;
    
    // 计算输入窗口的起始位置
    int h_start = h_out * stride;
    int w_start = w_out * stride;
    
    // 获取前向传播时保存的mask
    int max_idx = mask[idx];
    int kh = max_idx / kernel_size;
    int kw = max_idx % kernel_size;
    
    // 计算最大值在输入中的位置
    int h_in = h_start + kh;
    int w_in = w_start + kw;
    
    if (h_in < H && w_in < W) {
        int in_idx = n * (C * H * W) + c * (H * W) + h_in * W + w_in;
        float grad_val = grad_out[idx];
        
        atomicAdd(&grad_in[in_idx], grad_val);
    }
}

// softmax步骤1: 计算每行最大值的reduce内核
__global__ void softmax_max_reduce_kernel(const float* input, float* row_max, int N, int C) {
    extern __shared__ float shared_max[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    // 每个线程读取一个元素
    float val = (tid < C) ? input[row * C + tid] : -FLT_MAX;
    shared_max[tid] = val;
    __syncthreads();
    
    // 并行归约求最大值
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }
    
    // 线程0写入行最大值
    if (tid == 0) {
        row_max[row] = shared_max[0];
    }
}

// softmax步骤2-3: 减去最大值并计算指数
__global__ void softmax_exp_kernel(const float* input, const float* row_max, float* exp_values, int N, int C) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    
    if (col < C) {
        int idx = row * C + col;
        exp_values[idx] = expf(input[idx] - row_max[row]);
    }
}

// softmax步骤4: 计算每行元素和的reduce内核
__global__ void softmax_sum_reduce_kernel(const float* exp_values, float* row_sum, int N, int C) {
    extern __shared__ float shared_sum[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    // 每个线程读取一个元素
    float val = (tid < C) ? exp_values[row * C + tid] : 0.0f;
    shared_sum[tid] = val;
    __syncthreads();
    
    // 并行归约求和
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }
    
    // 线程0写入行和
    if (tid == 0) {
        row_sum[row] = shared_sum[0];
    }
}

// softmax步骤5: 除以行和
__global__ void softmax_normalize_kernel(const float* exp_values, const float* row_sum, float* output, int N, int C) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    
    if (col < C) {
        int idx = row * C + col;
        output[idx] = exp_values[idx] / row_sum[row];
    }
}

// 计算每个样本的交叉熵损失
__global__ void cross_entropy_forward_kernel(const float* probs, const float* labels, 
                                           float* sample_losses, int N, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        int label = static_cast<int>(labels[idx]);
        float prob_true_class = probs[idx * C + label];
        
        // 避免log(0)的情况
        if (prob_true_class < 1e-12f) {
            prob_true_class = 1e-12f;
        }
        
        sample_losses[idx] = -logf(prob_true_class);
    }
}

// 交叉熵损失反向传播
__global__ void cross_entropy_backward_kernel(const float* probs, const float* labels, 
                                            float* grad, int N, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N * C) {
        int n = idx / C;        // 样本索引
        int c = idx % C;        // 类别索引
        int label = static_cast<int>(labels[n]);
        
        // 根据推导结果: dL/da_i = p_i - y_i
        // y_i 是one-hot编码的真实标签
        if (c == label) {
            grad[idx] = (probs[idx] - 1.0f) / N;  // 除以N是因为我们计算的是平均损失
        } else {
            grad[idx] = probs[idx] / N;            // 除以N是因为我们计算的是平均损失
        }
    }
}

// 归约求和
__global__ void reduce_sum_kernel(const float* input, float* output, int n) {
    extern __shared__ float shared_data[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    
    // 加载数据到共享内存
    shared_data[tid] = (idx < n) ? input[idx] : 0.0f;
    __syncthreads();
    
    // 并行归约求和
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }
    
    // 线程0写入结果
    if (tid == 0) {
        output[0] = shared_data[0];
    }
}

// ==================== batchnorm 核函数 ====================

// 计算每个通道的均值和方差的核函数
// 每个线程块负责一个通道，块内线程跨样本归约
__global__ void batch_norm_mean_var_kernel(const float* input, float* mean, float* var, int N, int C) {
    extern __shared__ float sdata[];
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    // 跨样本加载
    for (int i = tid; i < N; i += blockSize) {
        float val = input[i * C + c];
        sum += val;
        sum_sq += val * val;
    }
    // 共享内存归约求和
    sdata[tid] = sum;
    __syncthreads();
    for (unsigned int s = blockSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    float mean_val = sdata[0] / N;
    // 归约 sum_sq
    sdata[tid] = sum_sq;
    __syncthreads();
    for (unsigned int s = blockSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    float mean_sq = sdata[0] / N;
    float var_val = fmaxf(mean_sq - mean_val * mean_val, 0.0f);
    if (tid == 0) {
        mean[c] = mean_val;
        var[c] = var_val;
    }
}

// 归一化核函数：每个线程处理一个元素
__global__ void batch_norm_forward_kernel(const float* input, const float* gamma, const float* beta, const float* mean, const float* var, float* x_hat, float* output, int N, int C, float epsilon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;
    int n = idx / C;
    int c = idx % C;
    float val = input[idx];
    float m = mean[c];
    float v = var[c];
    float x_hat_val = (val - m) / sqrtf(v + epsilon);
    x_hat[idx] = x_hat_val;
    output[idx] = gamma[c] * x_hat_val + beta[c];
}

// 测试模式的归一化核函数：每个线程处理一个元素
__global__ void batch_norm_eval_forward_kernel(const float* input, const float* gamma, const float* beta, const float* mean, const float* var, float* output, int N, int C, float epsilon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;
    int n = idx / C;
    int c = idx % C;
    float val = input[idx];
    float m = mean[c];
    float v = var[c];
    float x_hat_val = (val - m) / sqrtf(v + epsilon);
    output[idx] = gamma[c] * x_hat_val + beta[c];
}

// BN 反向传播归约核函数：计算 grad_gamma 和 grad_beta
__global__ void batch_norm_backward_reduce_kernel(const float* grad_output, const float* x_hat,
                                                  float* grad_gamma, float* grad_beta, int N, int C) {
    extern __shared__ float sdata[];
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    float sum_dy = 0.0f;
    float sum_dy_xhat = 0.0f;
    // 跨样本迭代
    for (int i = tid; i < N; i += blockSize) {
        int idx = i * C + c;
        float dy = grad_output[idx];
        sum_dy += dy;
        sum_dy_xhat += dy * x_hat[idx];
    }
    // 归约 sum_dy
    sdata[tid] = sum_dy;
    __syncthreads();
    for (unsigned int s = blockSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    float total_sum_dy = sdata[0];
    // 归约 sum_dy_xhat
    sdata[tid] = sum_dy_xhat;
    __syncthreads();
    for (unsigned int s = blockSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    float total_sum_dy_xhat = sdata[0];
    if (tid == 0) {
        grad_gamma[c] = total_sum_dy_xhat;
        grad_beta[c] = total_sum_dy;
    }
}

// BN 反向传播输入梯度核函数：计算 grad_input
__global__ void batch_norm_backward_input_kernel(const float* grad_output, const float* x_hat, const float* gamma,
                                                 const float* var, const float* grad_gamma, const float* grad_beta,
                                                 float* grad_input, int N, int C, float epsilon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;
    int n = idx / C;
    int c = idx % C;
    float dy = grad_output[idx];
    float x_hat_val = x_hat[idx];
    float inv_std = 1.0f / sqrtf(var[c] + epsilon);
    float dy_hat = gamma[c] * dy;
    float sum_dy_hat = gamma[c] * grad_beta[c];          // grad_beta = sum_dy
    float sum_dy_hat_xhat = gamma[c] * grad_gamma[c];    // grad_gamma = sum_dy_xhat
    float dx_hat = dy_hat;
    float dx = (dx_hat - sum_dy_hat / N - x_hat_val * sum_dy_hat_xhat / N) * inv_std;
    grad_input[idx] = dx;
}

// 更新 running 统计量的核函数
__global__ void update_running_kernel(float* running_mean, float* running_var, const float* mean, const float* var, float momentum, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean[c];
    running_var[c] = (1.0f - momentum) * running_var[c] + momentum * var[c];
}

// ==================== 全局平均池化核函数 ====================

// 全局平均池化前向传播核函数
__global__ void global_avg_pool_forward_kernel(const float* input, float* output, int N, int C, int H, int W) {
    extern __shared__ float sdata[];
    int c = blockIdx.x % C;  // 通道索引
    int n = blockIdx.x / C;  // 样本索引
    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    int spatial_size = H * W;
    float sum = 0.0f;
    // 跨空间位置加载
    for (int i = tid; i < spatial_size; i += blockSize) {
        int h = i / W;
        int w = i % W;
        int idx = n * (C * H * W) + c * (H * W) + h * W + w;
        sum += input[idx];
    }
    // 共享内存归约求和
    sdata[tid] = sum;
    __syncthreads();
    for (unsigned int s = blockSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    // 线程0写入平均值
    if (tid == 0) {
        output[n * C + c] = sdata[0] / spatial_size;
    }
}

// 全局平均池化反向传播核函数
__global__ void global_avg_pool_backward_kernel(const float* grad_output, float* grad_input, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;
    int spatial_size = H * W;
    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    int spatial_idx = remainder % (H * W);
    int out_idx = n * C + c;
    grad_input[idx] = grad_output[out_idx] / spatial_size;
}

// ==================== 主计算函数 ====================

extern "C" {
    void fc_forward(float* in, float* out, float* weight, float* bias, int N, int Cin, int Cout) {
        float* ones;
        cudaMalloc(&ones, N * sizeof(float));
        set_ones << <(N + 255) / 256, 256 >> > (ones, N);
        cudaDeviceSynchronize();

        cublasHandle_t handle;
        cublasCreate(&handle);
        
        // output = in * weight^T
        gemm_gpu(CUBLAS_OP_N, CUBLAS_OP_T, N, Cout, Cin, 1.0f, in, weight, 0.0f, out);
        cudaDeviceSynchronize();

        // add bias: output += ones^T * bias
        gemm_gpu(CUBLAS_OP_T, CUBLAS_OP_N, N, Cout, 1, 1.0f, ones, bias, 1.0f, out);
        cudaDeviceSynchronize();

        cublasDestroy(handle);
        cudaFree(ones);
    }

    void fc_backward(float* in, float* weight, float* bias, int N, int Cin, int Cout,
        float* grad_out, float* grad_in, float* grad_weight, float* grad_bias) {
        float* ones;
        cudaMalloc(&ones, N * sizeof(float));
        set_ones << <(N + 255) / 256, 256 >> > (ones, N);
        cudaDeviceSynchronize();

        cublasHandle_t handle;
        cublasCreate(&handle);
        
        // dW = grad_out^T * in
        gemm_gpu(CUBLAS_OP_T, CUBLAS_OP_N, Cout, Cin, N, 1.0f, grad_out, in, 0.0f, grad_weight);
        cudaDeviceSynchronize();

        // db = ones^T * grad_out
        gemm_gpu(CUBLAS_OP_T, CUBLAS_OP_N, 1, Cout, N, 1.0f, ones, grad_out, 0.0f, grad_bias);
        cudaDeviceSynchronize();

        // dX = grad_out * weight
        gemm_gpu(CUBLAS_OP_N, CUBLAS_OP_N, N, Cin, Cout, 1.0f, grad_out, weight, 0.0f, grad_in);
        cudaDeviceSynchronize();

        cublasDestroy(handle);
        cudaFree(ones);
    }

    void conv_forward(float* in, float* out, float* weight,
        int N, int Cin, int Cout, int H, int W, int kernel_size, int stride, int padding) {
        cublasHandle_t handle;
        cublasCreate(&handle);

        const int out_h = (H + 2 * padding - kernel_size) / stride + 1;
        const int out_w = (W + 2 * padding - kernel_size) / stride + 1;

        // 计算im2col后的矩阵尺寸
        const int col_height = Cin * kernel_size * kernel_size;  // K = Cin*3*3
        const int col_width = N * out_h * out_w;                 // M = N*H*W

        // 分配设备内存
        float* X_col, * W_flat, * d_out_temp;
        cudaMalloc(&X_col, col_height * col_width * sizeof(float));
        cudaMalloc(&W_flat, col_height * Cout * sizeof(float));  // [K, Cout]
        cudaMalloc(&d_out_temp, Cout * col_width * sizeof(float)); // [Cout, M]

        // 展平权重，从 [Cout, Cin, 3, 3] 到 [K, Cout]
        int total_threads = Cout * col_height;
        int block_size = 256;
        int grid_size = (total_threads + block_size - 1) / block_size;
        flatten_weight_kernel << <grid_size, block_size >> > (
            weight, W_flat, Cout, Cin, kernel_size, kernel_size);
        cudaDeviceSynchronize();

        // 打印展平的权重矩阵，需拷贝回主机
        // std::vector<float> h_weight_flat(col_height * Cout);
        // cudaMemcpy(h_weight_flat.data(), W_flat, col_height * Cout * sizeof(float), 
        //            cudaMemcpyDeviceToHost);
        // print_matrix("W_flat", h_weight_flat.data(), col_height, Cout);

        // im2col
        total_threads = N * out_h * out_w * Cin * kernel_size * kernel_size;
        block_size = 256;
        grid_size = (total_threads + block_size - 1) / block_size;

        im2col_kernel << <grid_size, block_size >> > (in, X_col, N, Cin, H, W, kernel_size, stride, padding);
        cudaDeviceSynchronize();

        // 打印im2col结果
        // std::vector<float> h_col(col_height * col_width);
        // cudaMemcpy(h_col.data(), X_col, col_height * col_width * sizeof(float), 
        //            cudaMemcpyDeviceToHost);
        // print_matrix("X_col", h_col.data(), col_height, col_width);

        // Y = X_col^T * W_flat
        const float alpha = 1.0f;
        const float beta = 0.0f;

        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            Cout, col_width, col_height,
            &alpha,
            W_flat, col_height,
            X_col, col_height,
            &beta,
            d_out_temp, Cout);

        // 将结果从 [Cout, M] 转换为 [N, Cout, out_h, out_w]
        grid_size = (N * Cout * out_h * out_w + block_size - 1) / block_size;
        reshape_output_kernel << <grid_size, block_size >> > (
            d_out_temp, out, N, Cout, out_h, out_w);
        cudaDeviceSynchronize();

        cudaFree(X_col);
        cudaFree(W_flat);
        cudaFree(d_out_temp);
        cublasDestroy(handle);
    }

    void conv_backward(float* in, float* weight,
        int N, int Cin, int Cout, int H, int W, int kernel_size, int stride, int padding,
        float* grad_out, float* grad_in, float* grad_weight) {
        cublasHandle_t handle;
        cublasCreate(&handle);
        
        const int out_h = (H + 2 * padding - kernel_size) / stride + 1;
        const int out_w = (W + 2 * padding - kernel_size) / stride + 1;

        const int col_height = Cin * kernel_size * kernel_size;  // K = Cin*3*3
        const int col_width = N * out_h * out_w;                 // M = N*H*W

        float* X_col, * W_flat, * grad_out_temp;
        float* grad_W_flat, * grad_X_col;

        cudaMalloc(&X_col, col_height * col_width * sizeof(float));
        cudaMalloc(&W_flat, col_height * Cout * sizeof(float));
        cudaMalloc(&grad_out_temp, Cout * col_width * sizeof(float));
        cudaMalloc(&grad_W_flat, col_height * Cout * sizeof(float));
        cudaMalloc(&grad_X_col, col_height * col_width * sizeof(float));

        // 初始化梯度为0
        cudaMemset(grad_in, 0, N * Cin * H * W * sizeof(float));
        cudaMemset(grad_weight, 0, Cout * Cin * kernel_size * kernel_size * sizeof(float));

        // 展平权重
        int block_size = 256;
        int grid_size = (Cout * col_height + block_size - 1) / block_size;
        flatten_weight_kernel << <grid_size, block_size >> > (
            weight, W_flat, Cout, Cin, kernel_size, kernel_size);
        cudaDeviceSynchronize();

        // im2col
        int total_threads = N * out_h * out_w * Cin * kernel_size * kernel_size;
        grid_size = (total_threads + block_size - 1) / block_size;
        im2col_kernel << <grid_size, block_size >> > (in, X_col, N, Cin, H, W, kernel_size, stride, padding);
        cudaDeviceSynchronize();

        // 将grad_out从 [N, Cout, out_h, out_w] 转换为列主序的 [Cout, N*out_h*out_w]
        grid_size = (N * Cout * out_h * out_w + block_size - 1) / block_size;
        reshape_grad_out_kernel << <grid_size, block_size >> > (
            grad_out, grad_out_temp, N, Cout, out_h, out_w);
        cudaDeviceSynchronize();

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // dW = X_col * dY^T  [K, M] * [M, Cout] = [K, Cout]
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
            col_height, Cout, col_width,
            &alpha,
            X_col, col_height,        // [K, M]
            grad_out_temp, Cout,      // [Cout, M] 但需要转置
            &beta,
            grad_W_flat, col_height); // [K, Cout]
        cudaDeviceSynchronize();

        // 恢复权重梯度形状
        grid_size = (Cout * col_height + block_size - 1) / block_size;
        unflatten_weight_grad_kernel << <grid_size, block_size >> > (
            grad_W_flat, grad_weight, Cout, Cin, kernel_size, kernel_size);
        cudaDeviceSynchronize();

        // dX_col = W * dY  [K, Cout] * [Cout, M] = [K, M]
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            col_height, col_width, Cout,
            &alpha,
            W_flat, col_height,       // [K, Cout]
            grad_out_temp, Cout,      // [Cout, M]
            &beta,
            grad_X_col, col_height);  // [K, M]
        cudaDeviceSynchronize();

        // col2im
        total_threads = N * out_h * out_w * Cin * kernel_size * kernel_size;
        grid_size = (total_threads + block_size - 1) / block_size;
        col2im_kernel << <grid_size, block_size >> > (
            grad_X_col, grad_in, N, Cin, H, W,
            kernel_size, stride, padding, out_h, out_w);
        cudaDeviceSynchronize();

        cudaFree(X_col);
        cudaFree(W_flat);
        cudaFree(grad_out_temp);
        cudaFree(grad_W_flat);
        cudaFree(grad_X_col);

        cublasDestroy(handle);
    }

    void maxpool_forward(float* in, float* out, int* mask,
        int N, int C, int H, int W,
        int kernel_size, int stride) {
        int out_h = (H - kernel_size) / stride + 1;
        int out_w = (W - kernel_size) / stride + 1;

        int total_elements = N * C * out_h * out_w;
        int block_size = 256;
        int grid_size = (total_elements + block_size - 1) / block_size;

        maxpool_forward_kernel << <grid_size, block_size >> > (
            in, out, mask, N, C, H, W, kernel_size, stride);
        cudaDeviceSynchronize();
    }

    void maxpool_backward(float* grad_out, float* grad_in, int* mask,
        int N, int C, int H, int W,
        int kernel_size, int stride) {
        int out_h = (H - kernel_size) / stride + 1;
        int out_w = (W - kernel_size) / stride + 1;

        int total_elements = N * C * out_h * out_w;
        int block_size = 256;
        int grid_size = (total_elements + block_size - 1) / block_size;

        cudaMemset(grad_in, 0, N * C * H * W * sizeof(float));

        maxpool_backward_kernel << <grid_size, block_size >> > (
            grad_out, grad_in, mask, N, C, H, W, kernel_size, stride);
        cudaDeviceSynchronize();
    }

    void softmax(float* in, float* out, int N, int C) {
        int block_size = 1;
        while (block_size < C) {
            block_size <<= 1;
        }
        block_size = min(block_size, 1024);

        float* d_row_max, * d_row_sum, * d_exp_values;
        cudaMalloc(&d_row_max, N * sizeof(float));
        cudaMalloc(&d_row_sum, N * sizeof(float));
        cudaMalloc(&d_exp_values, N * C * sizeof(float));

        // 步骤1: 计算每行最大值
        softmax_max_reduce_kernel << <N, block_size, block_size * sizeof(float) >> > (
            in, d_row_max, N, C);
        cudaDeviceSynchronize();

        // 步骤2-3: 减去最大值并计算指数
        softmax_exp_kernel << <N, block_size >> > (
            in, d_row_max, d_exp_values, N, C);
        cudaDeviceSynchronize();

        // 步骤4: 计算每行指数和
        softmax_sum_reduce_kernel << <N, block_size, block_size * sizeof(float) >> > (
            d_exp_values, d_row_sum, N, C);
        cudaDeviceSynchronize();

        // 步骤5: 归一化得到softmax结果
        softmax_normalize_kernel << <N, block_size >> > (
            d_exp_values, d_row_sum, out, N, C);
        cudaDeviceSynchronize();

        cudaFree(d_row_max);
        cudaFree(d_row_sum);
        cudaFree(d_exp_values);
    }

    void CELoss(float* logits, float* labels, float* loss, int N, int C) {
        float* probs;
        cudaMalloc(&probs, N * C * sizeof(float));
        softmax(logits, probs, N, C);

        // 计算交叉熵损失
        int block_size = 256;
        int grid_size = (N + block_size - 1) / block_size;

        // 临时存储每个样本的损失
        float* sample_losses;
        cudaMalloc(&sample_losses, N * sizeof(float));

        // 计算每个样本的交叉熵损失
        cross_entropy_forward_kernel << <grid_size, block_size >> > (probs, labels, sample_losses, N, C);
        cudaDeviceSynchronize();

        // 归约计算平均损失
        reduce_sum_kernel << <1, block_size, block_size * sizeof(float) >> > (sample_losses, loss, N);
        cudaDeviceSynchronize();

        // 计算所有样本的平均损失
        float h_loss;
        cudaMemcpy(&h_loss, loss, sizeof(float), cudaMemcpyDeviceToHost);
        h_loss /= N;
        cudaMemcpy(loss, &h_loss, sizeof(float), cudaMemcpyHostToDevice);

        cudaFree(probs);
        cudaFree(sample_losses);
    }

    void CELoss_backward(float* logits, float* labels, float* grad, int N, int C) {
        float* probs;
        cudaMalloc(&probs, N * C * sizeof(float));
        softmax(logits, probs, N, C);

        // 计算梯度: grad = p_i - y_i
        int total_threads = N * C;
        int block_size = 256;
        int grid_size = (total_threads + block_size - 1) / block_size;

        cross_entropy_backward_kernel << <grid_size, block_size >> > (probs, labels, grad, N, C);
        cudaDeviceSynchronize();

        cudaFree(probs);
    }

    void batchnorm_forward_train(const float* input, const float* gamma, const float* beta,
                                 float* running_mean, float* running_var, float momentum,
                                 float* output, float* x_hat, float* mean, float* var,
                                 int N, int C, float epsilon) {
        // 计算均值和方差
        int blockSize = 256;
        int gridSize = C;
        size_t sharedMem = blockSize * sizeof(float);
        batch_norm_mean_var_kernel<<<gridSize, blockSize, sharedMem>>>(input, mean, var, N, C);
        cudaDeviceSynchronize();

        // 归一化并计算输出
        int total = N * C;
        int blockSize2 = 256;
        int gridSize2 = (total + blockSize2 - 1) / blockSize2;
        batch_norm_forward_kernel<<<gridSize2, blockSize2>>>(input, gamma, beta, mean, var, x_hat, output, N, C, epsilon);
        cudaDeviceSynchronize();

        // 更新running统计量
        update_running_kernel<<<(C + 255)/256, 256>>>(running_mean, running_var, mean, var, momentum, C);
        cudaDeviceSynchronize();
    }

    void batchnorm_forward_eval(const float* input, const float* gamma, const float* beta,
                                const float* running_mean, const float* running_var,
                                float* output, int N, int C, float epsilon) {
        // 直接使用running统计量进行归一化
        int total = N * C;
        int blockSize = 256;
        int gridSize = (total + blockSize - 1) / blockSize;
        batch_norm_eval_forward_kernel<<<gridSize, blockSize>>>(input, gamma, beta, running_mean, running_var, output, N, C, epsilon);
        cudaDeviceSynchronize();
    }

    void batchnorm_backward(const float* grad_output, const float* x_hat, const float* gamma, const float* var,
                            float* grad_gamma, float* grad_beta, float* grad_input,
                            int N, int C, float epsilon) {
        // 计算gamma和beta的梯度
        int blockSize = 256;
        int gridSize = C;
        size_t sharedMem = blockSize * sizeof(float);
        batch_norm_backward_reduce_kernel<<<gridSize, blockSize, sharedMem>>>(grad_output, x_hat, grad_gamma, grad_beta, N, C);
        cudaDeviceSynchronize();

        // 计算输入梯度
        int total = N * C;
        int blockSize2 = 256;
        int gridSize2 = (total + blockSize2 - 1) / blockSize2;
        batch_norm_backward_input_kernel<<<gridSize2, blockSize2>>>(grad_output, x_hat, gamma, var, grad_gamma, grad_beta, grad_input, N, C, epsilon);
        cudaDeviceSynchronize();
    }

    void global_avg_pool_forward(const float* input, float* output, int N, int C, int H, int W) {
        int num_blocks = N * C;
        int block_size = 256;
        int shared_mem_size = block_size * sizeof(float);
        global_avg_pool_forward_kernel<<<num_blocks, block_size, shared_mem_size>>>(input, output, N, C, H, W);
        cudaDeviceSynchronize();
    }

    void global_avg_pool_backward(const float* grad_output, float* grad_input, int N, int C, int H, int W) {
        int total_elements = N * C * H * W;
        int block_size = 256;
        int grid_size = (total_elements + block_size - 1) / block_size;
        global_avg_pool_backward_kernel<<<grid_size, block_size>>>(grad_output, grad_input, N, C, H, W);
        cudaDeviceSynchronize();
    }
}

// ==================== pybind11绑定部分 ====================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

PYBIND11_MODULE(MyGo, m) {
    m.doc() = "MyGo CUDA accelerated neural network layers";
    
    m.def("fc_forward", [](uintptr_t in_ptr, uintptr_t out_ptr, uintptr_t weight_ptr, uintptr_t bias_ptr,
                          int N, int Cin, int Cout) {
        fc_forward(reinterpret_cast<float*>(in_ptr), 
                   reinterpret_cast<float*>(out_ptr),
                   reinterpret_cast<float*>(weight_ptr),
                   reinterpret_cast<float*>(bias_ptr),
                   N, Cin, Cout);
    }, "Fully connected layer forward propagation",
       pybind11::arg("in"), pybind11::arg("out"), 
       pybind11::arg("weight"), pybind11::arg("bias"),
       pybind11::arg("N"), pybind11::arg("Cin"), pybind11::arg("Cout"));
    
    m.def("fc_backward", [](uintptr_t in_ptr, uintptr_t weight_ptr, uintptr_t bias_ptr,
                           int N, int Cin, int Cout,
                           uintptr_t grad_out_ptr, uintptr_t grad_in_ptr, 
                           uintptr_t grad_weight_ptr, uintptr_t grad_bias_ptr) {
        fc_backward(reinterpret_cast<float*>(in_ptr), 
                    reinterpret_cast<float*>(weight_ptr),
                    reinterpret_cast<float*>(bias_ptr),
                    N, Cin, Cout,
                    reinterpret_cast<float*>(grad_out_ptr),
                    reinterpret_cast<float*>(grad_in_ptr),
                    reinterpret_cast<float*>(grad_weight_ptr),
                    reinterpret_cast<float*>(grad_bias_ptr));
    }, "Fully connected layer backward propagation",
       pybind11::arg("in"), pybind11::arg("weight"), pybind11::arg("bias"),
       pybind11::arg("N"), pybind11::arg("Cin"), pybind11::arg("Cout"),
       pybind11::arg("grad_out"), pybind11::arg("grad_in"), 
       pybind11::arg("grad_weight"), pybind11::arg("grad_bias"));
    
    m.def("conv_forward", [](uintptr_t in_ptr, uintptr_t out_ptr, uintptr_t weight_ptr,
                            int N, int Cin, int Cout, int H, int W,
                            int kernel_size, int stride, int padding) {
        conv_forward(reinterpret_cast<float*>(in_ptr),
                     reinterpret_cast<float*>(out_ptr),
                     reinterpret_cast<float*>(weight_ptr),
                     N, Cin, Cout, H, W, kernel_size, stride, padding);
    }, "Convolutional layer forward propagation",
       pybind11::arg("in"), pybind11::arg("out"), pybind11::arg("weight"),
       pybind11::arg("N"), pybind11::arg("Cin"), pybind11::arg("Cout"),
       pybind11::arg("H"), pybind11::arg("W"),
       pybind11::arg("kernel_size"), pybind11::arg("stride"), pybind11::arg("padding"));

    m.def("conv_backward", [](uintptr_t in_ptr, uintptr_t weight_ptr,
                             int N, int Cin, int Cout, int H, int W,
                             int kernel_size, int stride, int padding,
                             uintptr_t grad_out_ptr, uintptr_t grad_in_ptr, 
                             uintptr_t grad_weight_ptr) {
        conv_backward(reinterpret_cast<float*>(in_ptr),
                      reinterpret_cast<float*>(weight_ptr),
                      N, Cin, Cout, H, W, kernel_size, stride, padding,
                      reinterpret_cast<float*>(grad_out_ptr),
                      reinterpret_cast<float*>(grad_in_ptr),
                      reinterpret_cast<float*>(grad_weight_ptr));
    }, "Convolutional layer backward propagation",
       pybind11::arg("in"), pybind11::arg("weight"),
       pybind11::arg("N"), pybind11::arg("Cin"), pybind11::arg("Cout"),
       pybind11::arg("H"), pybind11::arg("W"),
       pybind11::arg("kernel_size"), pybind11::arg("stride"), pybind11::arg("padding"),
       pybind11::arg("grad_out"), pybind11::arg("grad_in"), 
       pybind11::arg("grad_weight"));

    m.def("maxpool_forward", [](uintptr_t in_ptr, uintptr_t out_ptr, uintptr_t mask_ptr,
                               int N, int C, int H, int W,
                               int kernel_size, int stride) {
        maxpool_forward(reinterpret_cast<float*>(in_ptr),
                        reinterpret_cast<float*>(out_ptr),
                        reinterpret_cast<int*>(mask_ptr),
                        N, C, H, W, kernel_size, stride);
    }, "Max pooling forward propagation",
       pybind11::arg("in"), pybind11::arg("out"), pybind11::arg("mask"),
       pybind11::arg("N"), pybind11::arg("C"), pybind11::arg("H"), pybind11::arg("W"),
       pybind11::arg("kernel_size"), pybind11::arg("stride"));
    
    m.def("maxpool_backward", [](uintptr_t grad_out_ptr, uintptr_t grad_in_ptr, uintptr_t mask_ptr,
                                int N, int C, int H, int W,
                                int kernel_size, int stride) {
        maxpool_backward(reinterpret_cast<float*>(grad_out_ptr),
                         reinterpret_cast<float*>(grad_in_ptr),
                         reinterpret_cast<int*>(mask_ptr),
                         N, C, H, W, kernel_size, stride);
    }, "Max pooling backward propagation",
       pybind11::arg("grad_out"), pybind11::arg("grad_in"), pybind11::arg("mask"),
       pybind11::arg("N"), pybind11::arg("C"), pybind11::arg("H"), pybind11::arg("W"),
       pybind11::arg("kernel_size"), pybind11::arg("stride"));
    
    m.def("softmax", [](uintptr_t in_ptr, uintptr_t out_ptr, int N, int C) {
        softmax(reinterpret_cast<float*>(in_ptr),
                reinterpret_cast<float*>(out_ptr),
                N, C);
    }, "Softmax function",
       pybind11::arg("in"), pybind11::arg("out"),
       pybind11::arg("N"), pybind11::arg("C"));
    
    m.def("CELoss", [](uintptr_t logits_ptr, uintptr_t labels_ptr, uintptr_t loss_ptr,
                      int N, int C) {
        CELoss(reinterpret_cast<float*>(logits_ptr),
               reinterpret_cast<float*>(labels_ptr),
               reinterpret_cast<float*>(loss_ptr),
               N, C);
    }, "Cross entropy loss",
       pybind11::arg("logits"), pybind11::arg("labels"), pybind11::arg("loss"),
       pybind11::arg("N"), pybind11::arg("C"));

    m.def("CELoss_backward", [](uintptr_t logits_ptr, uintptr_t labels_ptr, uintptr_t grad_ptr,
                               int N, int C) {
        CELoss_backward(reinterpret_cast<float*>(logits_ptr),
                        reinterpret_cast<float*>(labels_ptr),
                        reinterpret_cast<float*>(grad_ptr),
                        N, C);
    }, "Cross entropy loss backward propagation",
       pybind11::arg("logits"), pybind11::arg("labels"), pybind11::arg("grad"),
       pybind11::arg("N"), pybind11::arg("C"));

    m.def("batchnorm_forward_train", [](uintptr_t input_ptr, uintptr_t gamma_ptr, uintptr_t beta_ptr,
                                        uintptr_t running_mean_ptr, uintptr_t running_var_ptr, float momentum,
                                        uintptr_t output_ptr, uintptr_t x_hat_ptr, uintptr_t mean_ptr, uintptr_t var_ptr,
                                        int N, int C, float epsilon) {
        batchnorm_forward_train(reinterpret_cast<const float*>(input_ptr),
                                reinterpret_cast<const float*>(gamma_ptr),
                                reinterpret_cast<const float*>(beta_ptr),
                                reinterpret_cast<float*>(running_mean_ptr),
                                reinterpret_cast<float*>(running_var_ptr),
                                momentum,
                                reinterpret_cast<float*>(output_ptr),
                                reinterpret_cast<float*>(x_hat_ptr),
                                reinterpret_cast<float*>(mean_ptr),
                                reinterpret_cast<float*>(var_ptr),
                                N, C, epsilon);
    }, "BatchNorm forward pass (training mode)",
       pybind11::arg("input"), pybind11::arg("gamma"), pybind11::arg("beta"),
       pybind11::arg("running_mean"), pybind11::arg("running_var"), pybind11::arg("momentum"),
       pybind11::arg("output"), pybind11::arg("x_hat"), pybind11::arg("mean"), pybind11::arg("var"),
       pybind11::arg("N"), pybind11::arg("C"), pybind11::arg("epsilon") = 1e-5f);

    m.def("batchnorm_forward_eval", [](uintptr_t input_ptr, uintptr_t gamma_ptr, uintptr_t beta_ptr,
                                       uintptr_t running_mean_ptr, uintptr_t running_var_ptr,
                                       uintptr_t output_ptr, int N, int C, float epsilon) {
        batchnorm_forward_eval(reinterpret_cast<const float*>(input_ptr),
                               reinterpret_cast<const float*>(gamma_ptr),
                               reinterpret_cast<const float*>(beta_ptr),
                               reinterpret_cast<const float*>(running_mean_ptr),
                               reinterpret_cast<const float*>(running_var_ptr),
                               reinterpret_cast<float*>(output_ptr),
                               N, C, epsilon);
    }, "BatchNorm forward pass (evaluation mode)",
       pybind11::arg("input"), pybind11::arg("gamma"), pybind11::arg("beta"),
       pybind11::arg("running_mean"), pybind11::arg("running_var"),
       pybind11::arg("output"), pybind11::arg("N"), pybind11::arg("C"), pybind11::arg("epsilon") = 1e-5f);

    m.def("batchnorm_backward", [](uintptr_t grad_output_ptr, uintptr_t x_hat_ptr, uintptr_t gamma_ptr, uintptr_t var_ptr,
                                   uintptr_t grad_gamma_ptr, uintptr_t grad_beta_ptr, uintptr_t grad_input_ptr,
                                   int N, int C, float epsilon) {
        batchnorm_backward(reinterpret_cast<const float*>(grad_output_ptr),
                           reinterpret_cast<const float*>(x_hat_ptr),
                           reinterpret_cast<const float*>(gamma_ptr),
                           reinterpret_cast<const float*>(var_ptr),
                           reinterpret_cast<float*>(grad_gamma_ptr),
                           reinterpret_cast<float*>(grad_beta_ptr),
                           reinterpret_cast<float*>(grad_input_ptr),
                           N, C, epsilon);
    }, "BatchNorm backward pass",
       pybind11::arg("grad_output"), pybind11::arg("x_hat"), pybind11::arg("gamma"), pybind11::arg("var"),
       pybind11::arg("grad_gamma"), pybind11::arg("grad_beta"), pybind11::arg("grad_input"),
        pybind11::arg("N"), pybind11::arg("C"), pybind11::arg("epsilon") = 1e-5f);

    m.def("global_avg_pool_forward", [](uintptr_t input_ptr, uintptr_t output_ptr,
                                       int N, int C, int H, int W) {
        global_avg_pool_forward(reinterpret_cast<const float*>(input_ptr),
                                reinterpret_cast<float*>(output_ptr),
                                N, C, H, W);
    }, "Global average pooling forward propagation",
       pybind11::arg("input"), pybind11::arg("output"),
       pybind11::arg("N"), pybind11::arg("C"), pybind11::arg("H"), pybind11::arg("W"));

    m.def("global_avg_pool_backward", [](uintptr_t grad_output_ptr, uintptr_t grad_input_ptr,
                                        int N, int C, int H, int W) {
        global_avg_pool_backward(reinterpret_cast<const float*>(grad_output_ptr),
                                 reinterpret_cast<float*>(grad_input_ptr),
                                 N, C, H, W);
    }, "Global average pooling backward propagation",
       pybind11::arg("grad_output"), pybind11::arg("grad_input"),
       pybind11::arg("N"), pybind11::arg("C"), pybind11::arg("H"), pybind11::arg("W"));
    
}
