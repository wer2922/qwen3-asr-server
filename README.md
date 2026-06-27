# Qwen3-ASR 本地语音识别服务

本地语音识别服务，使用 Qwen3-ASR 模型进行语音转文字，提供 OpenAI 兼容的 API 接口。

本项目使用 **PyTorch + CUDA** 在 Windows/WSL2 + NVIDIA GPU 上运行。

## 支持的模型

| 模型 | 精度 | 说明 |
|------|------|------|
| Qwen3-ASR-1.7B | bfloat16 / float16 | 推荐，精度最高 |

> **模型兼容性说明**：Qwen3-ASR 官方提供了标准 PyTorch 格式的模型 (`Qwen/Qwen3-ASR-1.7B`)，原生支持 CUDA 推理，无需更换模型。原 MLX 版本使用的 `mlx-community/Qwen3-ASR-1.7B-8bit` 是 Apple Silicon 专属量化版本，已替换为官方 PyTorch 版本。

## 环境要求

### 硬件要求

| 配置 | 最低 | 推荐 |
|------|------|------|
| GPU | NVIDIA GTX 1060 (6GB VRAM) | NVIDIA RTX 3060+ (12GB+ VRAM) |
| 内存 | 16 GB | 32 GB |
| 磁盘 | 10 GB 可用空间 | 20 GB 可用空间 |

### 软件要求

- **Windows 10/11** (需要 WSL2)
- **WSL2** (Ubuntu 22.04 推荐)
- **NVIDIA 驱动** (Windows 侧安装，WSL2 自动共享)
- Python 3.10+

## 项目结构

```
qwen3-asr-server/
├── asr_server.py          # ASR 服务主程序（FastAPI + Uvicorn）
├── requirements.txt       # Python 依赖
├── setup_wsl2.sh          # WSL2 一键安装脚本
├── run.sh                 # 后台服务管理脚本
├── server.json            # 服务配置（自动生成）
├── README.md              # 本文件
├── .gitignore             # Git 忽略规则
├── models/                # 模型文件（可选，本地缓存）
│   └── Qwen3-ASR-1.7B/
└── logs/                  # 服务日志（按日分割）
    └── asr_server_20260624.log
```

## 快速开始 (WSL2)

### 1. 前置条件：安装 WSL2 和 NVIDIA 驱动

在 Windows 中：

```powershell
# 安装 WSL2
wsl --install

# 确保已安装 NVIDIA 驱动（Game Ready 或 Studio 驱动均可）
# 下载: https://www.nvidia.com/download/
```

### 2. 一键安装

在 WSL2 终端中：

```bash
cd /path/to/qwen3-asr-server
bash setup_wsl2.sh
```

该脚本会自动：
- 安装系统依赖 (libsndfile, ffmpeg)
- 创建 Python 虚拟环境
- 安装 PyTorch (CUDA) + qwen-asr + 所有依赖
- 验证 GPU 是否可用

### 3. 启动服务

**前台运行：**
```bash
source .venv/bin/activate
python asr_server.py
```

**后台运行（推荐）：**
```bash
./run.sh start      # 启动
./run.sh stop       # 停止
./run.sh restart    # 重启
./run.sh status     # 查看状态
```

服务将在 `http://127.0.0.1:8000` 启动。

### 4. 从 Windows 访问服务

WSL2 中的服务可以直接通过 `http://localhost:8000` 从 Windows 浏览器或应用访问。

### 5. 测试转录

```bash
# 使用 Whisper 兼容 API（文件上传）
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@audio/test.mp3" \
  -F "model=Qwen3-ASR-1.7B"

# 使用 OpenAI 兼容 API（URL 方式）
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-ASR-1.7B",
    "messages": [{
      "role": "user",
      "content": [{
        "type": "audio_url",
        "audio_url": {"url": "file:///path/to/audio.wav"}
      }]
    }]
  }'
```

## API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/v1/models` | GET | 列出可用模型 |
| `/api/v1/models` | GET | 列出可用模型（LM Studio 兼容） |
| `/v1/chat/completions` | POST | OpenAI 兼容的语音识别 |
| `/api/v1/chat` | POST | OpenAI 兼容（LM Studio 兼容） |
| `/v1/audio/transcriptions` | POST | Whisper 兼容的语音识别 |
| `/api/v1/models/load` | POST | 模型加载（LM Studio 兼容） |
| `/health` | GET | 健康检查（显示 GPU 信息） |

## Python 调用示例

```python
import requests

# Whisper 风格 API
url = "http://localhost:8000/v1/audio/transcriptions"
files = {"file": open("audio/test.mp3", "rb")}
data = {"model": "Qwen3-ASR-1.7B"}
response = requests.post(url, files=files, data=data)
print(response.json()["text"])
```

## 配置选项

```bash
# 指定端口和精度
python asr_server.py --port 8080 --dtype float16

# 启动时预加载模型并执行 warmup（推荐，消除首次请求延迟）
python asr_server.py --preload

# 精度选项:
#   bfloat16 (默认，推荐 Ampere RTX 30xx 及以上)
#   float16  (兼容性更好，适合 GTX 10xx/16xx)
#   float32  (最高精度，显存占用翻倍)

# 后台运行时修改 run.sh 中的 PORT 变量
```

> `--preload` 会在启动时加载模型并运行一次 warmup 推理，预编译 CUDA kernel。
> 不使用 `--preload` 时，warmup 会在首次请求时自动执行（首次请求会慢 2-5 秒）。

## 支持的语言

中文、英语、粤语、阿拉伯语、德语、法语、西班牙语、葡萄牙语、印尼语、意大利语、韩语、俄语、泰语、越南语、日语、土耳其语、Hindi、马来语、荷兰语、瑞典语、丹麦语、芬兰语、波兰语、捷克语、菲律宾语、波斯语、希腊语、罗马尼亚语、匈牙利语、马其顿语

## 显存占用参考

| 精度 | 显存占用 | 适用 GPU |
|------|---------|----------|
| bfloat16 | ~4.5 GB | RTX 3060+ |
| float16 | ~4.5 GB | GTX 1660+ |
| float32 | ~9 GB | RTX 3080+ |

## 故障排除

### 模型加载失败
- 确保已安装 `qwen-asr`：`pip install qwen-asr`
- 首次运行需要从 HuggingFace 下载模型（约 3.5GB），请耐心等待
- 如在中国大陆，设置 HuggingFace 镜像：
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```
- 也可手动下载模型到 `models/` 目录：
  ```bash
  pip install huggingface_hub
  huggingface-cli download Qwen/Qwen3-ASR-1.7B --local-dir ./models/Qwen3-ASR-1.7B
  ```

### CUDA 不可用
- 确保已在 Windows 中安装 NVIDIA 驱动
- 重启 WSL2：在 PowerShell 中运行 `wsl --shutdown`，然后重新打开 WSL 终端
- 验证：`nvidia-smi` 应能显示 GPU 信息

### 显存不足
- 使用 `--dtype float16` 可减少显存占用
- 1.7B 模型需要约 4.5GB VRAM (fp16/bf16)
- 如果 GPU 显存不足，可考虑使用 Qwen3-ASR-0.6B 版本

### 查看日志
```bash
# 查看今天的日志
tail -f logs/asr_server_$(date +%Y%m%d).log

# 查看所有日志
ls -la logs/
```

## 技术架构变化

本版本从 MLX (Apple Silicon) 迁移到 PyTorch CUDA：

| 组件 | 原版 (MLX) | 现版 (CUDA) |
|------|-----------|-------------|
| 推理框架 | mlx-audio | qwen-asr (PyTorch) |
| 模型 | mlx-community/Qwen3-ASR-1.7B-8bit | Qwen/Qwen3-ASR-1.7B |
| GPU 加速 | Metal (Apple Silicon) | CUDA (NVIDIA) |
| 平台 | macOS | Windows/WSL2, Linux |
| 内存管理 | mx.set_wired_limit() | torch.cuda (自动) |
| Warmup | Metal shader 预编译 | CUDA kernel 预编译 |