# 1. 使用官方的 PyTorch + CUDA 基础镜像 (这里以 PyTorch 2.2 + CUDA 12.1 为例)
# 这个镜像已经完美配置好了 nvidia 驱动映射和基础的 C++ 编译环境
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

# 2. 设置容器内的工作目录
WORKDIR /workspace

# 3. 把宿主机（云服务器）的 requirements.txt 拷进容器
COPY requirements.txt .

# 4. 安装 Python 依赖 (使用了清华源加速下载)
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 5. 设置默认启动命令 (打开一个交互式终端)
CMD ["/bin/bash"]