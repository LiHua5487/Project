import os
import torch
import subprocess
import shutil
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# 强制使用 conda 环境中的 CUDA
conda_prefix = os.environ.get('CONDA_PREFIX', '')
cuda_path = os.path.join(conda_prefix, 'Library')

print(f"强制使用 CUDA 路径: {cuda_path}")

# 设置环境变量
os.environ['CUDA_HOME'] = cuda_path
os.environ['CUDA_PATH'] = cuda_path

# 将 CUDA bin 目录添加到 PATH
cuda_bin = os.path.join(cuda_path, 'bin')
if cuda_bin not in os.environ['PATH']:
    os.environ['PATH'] = cuda_bin + ';' + os.environ['PATH']

# 验证 nvcc 版本
try:
    result = subprocess.run(['nvcc', '--version'], capture_output=True, text=True)
    print(f"NVCC 版本信息:\n{result.stdout}")
except Exception as e:
    print(f"无法运行 nvcc: {e}")

# 创建一个自定义的 BuildExtension 来绕过版本检查
class CustomBuildExtension(BuildExtension):
    def build_extensions(self):
        # 在构建扩展之前，修改 torch 的 CUDA 版本检测
        original_check_cuda_version = torch.utils.cpp_extension._check_cuda_version
        
        def patched_check_cuda_version(*args, **kwargs):
            print("跳过 CUDA 版本检查")
            return
        
        # 临时替换版本检查函数
        torch.utils.cpp_extension._check_cuda_version = patched_check_cuda_version
        
        try:
            # 调用父类的构建方法
            super().build_extensions()
        finally:
            # 恢复原始函数
            torch.utils.cpp_extension._check_cuda_version = original_check_cuda_version

# MyGo 扩展配置
mygo_extension = CUDAExtension(
    name="MyGo",
    sources=["MyGo.cu"],
    include_dirs=[
        os.path.join(cuda_path, 'include'),
    ],
    library_dirs=[
        os.path.join(cuda_path, 'lib', 'x64'),
    ],
    libraries=["cudart", "cublas"],
    extra_compile_args={
        "cxx": ["-O3", "-std=c++17"],
        "nvcc": [
            "-O3", 
            "--ptxas-options=-v", 
            "-lineinfo",
            "-std=c++17",
        ]
    },
)

setup(
    name="MyGo",
    version="0.1.0",
    description="A Python package with CUDA Calculation",
    ext_modules=[mygo_extension],
    cmdclass={"build_ext": CustomBuildExtension},
    zip_safe=False,
)
