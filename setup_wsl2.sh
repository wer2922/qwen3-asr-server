#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────
# Qwen3-ASR Server - WSL2 一键安装脚本
# 适用于 Windows 10/11 + WSL2 + NVIDIA GPU (CUDA)
# ──────────────────────────────────────────────────────────────────────
# 使用方法:
#   1. 在 Windows 中安装 WSL2: wsl --install
#   2. 在 Windows 中安装 NVIDIA 驱动: https://www.nvidia.com/download/
#   3. 在 WSL2 终端中运行: bash setup_wsl2.sh
# ──────────────────────────────────────────────────────────────────────

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }
step()  { echo -e "${BLUE}[STEP]${NC} $*"; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "============================================"
echo " Qwen3-ASR Server - WSL2 安装脚本"
echo " Windows + WSL2 + NVIDIA CUDA"
echo "============================================"
echo ""

# ─── Step 1: 检查 WSL2 环境 ────────────────────────────────────────
step "1/6 检查 WSL2 环境..."

if ! grep -qi "microsoft" /proc/version 2>/dev/null; then
    warn "未检测到 WSL 环境。如果你在纯 Linux 上运行，此脚本同样适用。"
fi

# ─── Step 2: 检查 NVIDIA GPU / CUDA ─────────────────────────────────
step "2/6 检查 NVIDIA GPU..."

if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
    info "NVIDIA GPU 驱动已安装"
else
    error "未检测到 nvidia-smi！"
    echo ""
    echo "请在 Windows 中安装 NVIDIA 驱动："
    echo "  https://www.nvidia.com/download/"
    echo ""
    echo "安装后重启 WSL2 终端再运行此脚本。"
    exit 1
fi

# ─── Step 3: 安装系统依赖 ──────────────────────────────────────────
step "3/6 安装系统依赖..."

if command -v apt-get &>/dev/null; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq \
        python3 python3-venv python3-pip \
        libsndfile1 libsndfile1-dev \
        ffmpeg \
        git curl wget
    info "系统依赖安装完成"
else
    warn "未检测到 apt-get，请手动安装: python3, libsndfile1, ffmpeg"
fi

# ─── Step 4: 创建 Python 虚拟环境 ───────────────────────────────────
step "4/6 创建 Python 虚拟环境..."

PYTHON="python3"
if ! command -v "$PYTHON" &>/dev/null; then
    PYTHON="python"
fi

VENV_DIR="$SCRIPT_DIR/.venv"

if [ -d "$VENV_DIR" ]; then
    warn "虚拟环境已存在: $VENV_DIR"
    read -p "是否删除并重建? [y/N] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "$VENV_DIR"
        info "已删除旧虚拟环境"
    else
        info "保留现有虚拟环境"
    fi
fi

if [ ! -d "$VENV_DIR" ]; then
    $PYTHON -m venv "$VENV_DIR"
    info "虚拟环境创建完成: $VENV_DIR"
fi

# 激活虚拟环境
source "$VENV_DIR/bin/activate"
pip install --upgrade pip -q

# ─── Step 5: 安装 Python 依赖 ──────────────────────────────────────
step "5/6 安装 Python 依赖..."

# 检测 CUDA 版本
CUDA_VER=""
if command -v nvidia-smi &>/dev/null; then
    CUDA_VER=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9.]+" 2>/dev/null || echo "")
fi

if [ -z "$CUDA_VER" ]; then
    warn "无法检测 CUDA 版本，使用 CUDA 12.4"
    CUDA_VER="12.4"
fi

CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
CUDA_MINOR=$(echo "$CUDA_VER" | cut -d. -f2)

info "检测到 CUDA 版本: $CUDA_VER"

# 根据 CUDA 版本选择 PyTorch 安装源
case "${CUDA_MAJOR}${CUDA_MINOR}" in
    126|127|128) TORCH_INDEX="cu128" ;;
    124|125)     TORCH_INDEX="cu124" ;;
    121|122|123) TORCH_INDEX="cu121" ;;
    118|119|120) TORCH_INDEX="cu118" ;;
    *)           TORCH_INDEX="cu124"
                 warn "不支持的 CUDA 版本，尝试 CUDA 12.4 兼容版本" ;;
esac

info "安装 PyTorch (CUDA $TORCH_INDEX)..."
pip install torch torchaudio --index-url "https://download.pytorch.org/whl/$TORCH_INDEX"

# 安装 qwen-asr 和其他依赖
info "安装 qwen-asr 和其他依赖..."
pip install qwen-asr>=0.0.6
pip install fastapi>=0.100.0 uvicorn>=0.23.0 python-multipart>=0.0.6
pip install soundfile>=0.12.0 numpy>=1.24.0

# 可选：FlashAttention-2 加速
info "尝试安装 FlashAttention-2 (可选，加速推理)..."
pip install flash-attn --no-build-isolation -q 2>/dev/null || {
    warn "FlashAttention-2 安装失败（不影响正常使用，仅推理速度略慢）"
}

# ─── Step 6: 验证安装 ──────────────────────────────────────────────
step "6/6 验证安装..."

echo ""
echo "--- Python 版本 ---"
python --version

echo ""
echo "--- PyTorch 信息 ---"
python -c "
import torch
print(f'PyTorch 版本: {torch.__version__}')
print(f'CUDA 可用:    {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU:          {torch.cuda.get_device_name(0)}')
    print(f'VRAM:         {torch.cuda.get_device_properties(0).total_mem // (1024**3)} GB')
"

echo ""
echo "--- qwen-asr 信息 ---"
python -c "import qwen_asr; print(f'qwen-asr 版本: {qwen_asr.__version__}')" 2>/dev/null || \
    warn "qwen-asr 版本检测失败，可能已安装但版本号 API 不同"

# ─── 完成 ────────────────────────────────────────────────────────────
echo ""
echo "============================================"
echo " 安装完成！"
echo "============================================"
echo ""
echo "使用方法:"
echo ""
echo "  1. 激活虚拟环境:"
echo "     source .venv/bin/activate"
echo ""
echo "  2. 前台启动服务:"
echo "     python asr_server.py"
echo ""
echo "  3. 后台启动服务 (推荐):"
echo "     ./run.sh start"
echo ""
echo "  4. 测试转录:"
echo "     curl -X POST http://localhost:8000/v1/audio/transcriptions \\"
echo "       -F \"file=@audio/test.mp3\" \\"
echo "       -F \"model=Qwen3-ASR-1.7B\""
echo ""
echo "  5. 查看 GPU 状态:"
echo "     curl http://localhost:8000/health"
echo ""
echo "首次运行会自动从 HuggingFace 下载模型 (约 3.5GB)，请耐心等待。"
echo "如在中国大陆，建议设置 HF 镜像:"
echo "  export HF_ENDPOINT=https://hf-mirror.com"
echo ""