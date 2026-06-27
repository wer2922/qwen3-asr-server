"""
Qwen3-ASR 本地语音识别服务
提供 OpenAI 兼容的 API 接口，使用 PyTorch + CUDA 加速（Windows/WSL2 + NVIDIA GPU）。

支持模型:
    - Qwen3-ASR-1.7B (PyTorch, fp16/bf16)

用法:
    python asr_server.py
    python asr_server.py --port 8000 --dtype float16
    # 或使用 run.sh 后台运行
    ./run.sh start
"""

import os
import json
import base64
import tempfile
import argparse
import logging
import time
import wave
from pathlib import Path
from typing import Optional, List

import numpy as np
import torch

import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse

# ─── Logging (daily log files) ───────────────────────────────────────
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / f"asr_server_{time.strftime('%Y%m%d')}.log"

_log_fmt = "%(asctime)s [%(levelname)s] %(message)s"
_log_datefmt = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(
    level=logging.INFO,
    format=_log_fmt,
    datefmt=_log_datefmt,
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
logger = logging.getLogger("qwen3-asr-server")

# ============================================================
# 全局配置
# ============================================================

SERVER_CONFIG_PATH = Path(__file__).parent / "server.json"
MODELS_DIR = Path(__file__).parent / "models"
DEFAULT_MODEL = "Qwen3-ASR-1.7B"

# 支持的模型列表（本地目录名 -> HuggingFace 模型名）
SUPPORTED_MODELS = {
    "Qwen3-ASR-1.7B": "Qwen/Qwen3-ASR-1.7B",
}

# ============================================================
# FastAPI 应用
# ============================================================

app = FastAPI(title="Qwen3-ASR Server", version="4.0.0")

# 全局模型实例缓存
_model_cache = {}
# 全局 dtype 配置
_dtype = torch.bfloat16


def resolve_model_path(model_name: str) -> str:
    """解析模型路径：优先本地，否则使用 HuggingFace 模型名"""
    local_path = MODELS_DIR / model_name
    if local_path.exists():
        return str(local_path)
    return SUPPORTED_MODELS.get(model_name, model_name)


def _check_cuda() -> bool:
    """检查 CUDA 是否可用，打印 GPU 信息"""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem // (1024 ** 3)
        logger.info(f"CUDA 可用: {gpu_name} ({gpu_mem} GB VRAM)")
        return True
    else:
        logger.warning("CUDA 不可用，将使用 CPU 推理（速度较慢）")
        return False


def _warmup_model(model):
    """Run a dummy inference to pre-compile CUDA kernels.

    The first PyTorch inference triggers CUDA kernel compilation which adds
    latency. This function runs a minimal inference at load time so
    real requests don't pay that cost.
    """
    tmp_path = None
    try:
        import soundfile as sf

        # Generate 0.5s of silence as warmup audio
        sr = 16000
        duration = 0.5
        samples = int(sr * duration)
        silence = np.zeros(samples, dtype=np.float32)

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = tmp.name
        sf.write(tmp_path, silence, sr)

        start = time.time()
        result = model.transcribe(audio=tmp_path)
        elapsed = time.time() - start

        logger.info(f"🔥 Warmup 完成 ({elapsed:.2f}s) — CUDA kernel 已预编译")
    except Exception as e:
        logger.warning(f"Warmup 失败（不影响正常使用）: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def load_model(model_name: str = None):
    """加载 Qwen3-ASR 模型（PyTorch CUDA 加速，带缓存）"""
    global _model_cache, _dtype

    if model_name is None:
        model_name = DEFAULT_MODEL

    if model_name in _model_cache:
        return _model_cache[model_name]

    model_path = resolve_model_path(model_name)
    logger.info(f"正在加载模型: {model_name} ({model_path}) ...")

    try:
        from qwen_asr import Qwen3ASRModel

        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        model = Qwen3ASRModel.from_pretrained(
            model_path,
            dtype=_dtype,
            device_map=device,
            max_inference_batch_size=32,
            max_new_tokens=256,
        )
        _model_cache[model_name] = model
        logger.info(f"✅ 模型 {model_name} 加载成功 (PyTorch CUDA)!")

        # Pre-compile CUDA kernels so first real request is fast
        _warmup_model(model)

        return model

    except ImportError:
        logger.error("❌ 未安装 qwen-asr，请运行: pip install qwen-asr")
        raise
    except Exception as e:
        logger.error(f"❌ 模型加载失败: {e}")
        raise


def _get_audio_duration(audio_path: str) -> float:
    """Get audio duration in seconds without loading the full file."""
    try:
        import soundfile as sf
        info = sf.info(audio_path)
        return info.duration
    except Exception:
        return 0.0


# ============================================================
# 音频分块配置
# ============================================================

# 超过此时长(秒)的音频会被分块处理，避免小模型陷入重复循环
CHUNK_THRESHOLD_SEC = 15 * 60  # 15 分钟
# 每块时长(秒)
CHUNK_DURATION_SEC = 10 * 60  # 10 分钟
# 块间重叠(秒)，避免在句中截断导致丢失内容
CHUNK_OVERLAP_SEC = 5


def _split_audio_chunks(audio_path: str) -> List[dict]:
    """将长音频按时长切分为多个块，返回临时文件路径列表。

    每个元素: {"path": str, "start_sec": float, "end_sec": float}
    调用方负责清理临时文件。
    """
    import soundfile as sf

    info = sf.info(audio_path)
    sr = info.samplerate
    total_frames = info.frames
    total_sec = info.duration

    chunk_frames = int(CHUNK_DURATION_SEC * sr)
    overlap_frames = int(CHUNK_OVERLAP_SEC * sr)
    step_frames = chunk_frames - overlap_frames

    # 读取整个音频（soundfile 对 WAV 很高效）
    audio_data, _ = sf.read(audio_path, dtype="float32")

    chunks = []
    start_frame = 0
    idx = 0
    while start_frame < total_frames:
        end_frame = min(start_frame + chunk_frames, total_frames)
        chunk_audio = audio_data[start_frame:end_frame]

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmp.name, chunk_audio, sr)
        tmp.close()

        chunks.append({
            "path": tmp.name,
            "start_sec": start_frame / sr,
            "end_sec": end_frame / sr,
            "index": idx,
        })

        logger.info(
            f"  分块 {idx}: {start_frame/sr:.1f}s - {end_frame/sr:.1f}s "
            f"({len(chunk_audio)/sr:.1f}s)"
        )

        start_frame += step_frames
        idx += 1

        # 最后一块已覆盖全部音频
        if end_frame >= total_frames:
            break

    return chunks


def _dedup_overlap(prev_text: str, curr_text: str, overlap_sec: float) -> str:
    """去除相邻块重叠区域可能产生的重复文本。

    策略：取前一块文本的尾部和当前块文本的头部，
    找最长公共子串作为重叠，去除当前块中的重复部分。
    """
    if not prev_text or not curr_text:
        return curr_text

    max_dup_chars = int(overlap_sec * 5) + 20
    tail = prev_text[-max_dup_chars:] if len(prev_text) > max_dup_chars else prev_text
    head = curr_text[:max_dup_chars] if len(curr_text) > max_dup_chars else curr_text

    for length in range(min(len(tail), len(head)), 0, -1):
        if tail[-length:] == head[:length]:
            return curr_text[length:]

    return curr_text


def transcribe_audio(model_name: str, audio_path: str) -> dict:
    """使用 PyTorch CUDA 转录音频"""
    model = load_model(model_name)
    logger.info(f"正在转录: {audio_path}")

    duration_sec = _get_audio_duration(audio_path)
    if duration_sec > 0:
        logger.info(f"音频时长: {duration_sec:.1f}s")

    start_time = time.time()

    # ── 长音频分块转录 ──────────────────────────────────────────
    if duration_sec > CHUNK_THRESHOLD_SEC:
        logger.info(
            f"音频超过 {CHUNK_THRESHOLD_SEC/60:.0f} 分钟，启用分块转录 "
            f"(每块 {CHUNK_DURATION_SEC/60:.0f} 分钟，重叠 {CHUNK_OVERLAP_SEC}s)"
        )
        chunks = _split_audio_chunks(audio_path)
        texts = []
        language = "unknown"

        try:
            for chunk in chunks:
                logger.info(
                    f"转录分块 {chunk['index']+1}/{len(chunks)}: "
                    f"{chunk['start_sec']:.1f}s - {chunk['end_sec']:.1f}s"
                )
                results = model.transcribe(audio=chunk['path'])
                chunk_text = results[0].text if results else ""
                if results and hasattr(results[0], 'language'):
                    language = results[0].language

                # 去除与前一块重叠区域的重复文本
                if texts:
                    chunk_text = _dedup_overlap(
                        texts[-1], chunk_text, CHUNK_OVERLAP_SEC
                    )

                texts.append(chunk_text)
                logger.info(
                    f"  分块 {chunk['index']+1} 完成: {chunk_text[:80]}..."
                )
        finally:
            # 清理临时分块文件
            for chunk in chunks:
                if os.path.exists(chunk['path']):
                    os.unlink(chunk['path'])

        text = "".join(texts)
        elapsed = time.time() - start_time
        logger.info(
            f"分块转录完成 [{language}] ({elapsed:.2f}s, {len(chunks)} 块): "
            f"{text[:100]}..."
        )
        return {"text": text, "language": language, "duration": elapsed}

    # ── 短音频：直接转录 ────────────────────────────────────────
    results = model.transcribe(audio=audio_path)
    elapsed = time.time() - start_time

    text = results[0].text if results else ""
    language = results[0].language if hasattr(results[0], 'language') else "unknown"

    logger.info(f"识别完成 [{language}] ({elapsed:.2f}s): {text[:100]}...")
    return {"text": text, "language": language, "duration": elapsed}


# ============================================================
# API 端点
# ============================================================

@app.get("/v1/models")
@app.get("/api/v1/models")
async def list_models():
    """列出可用模型（兼容 OpenAI / LM Studio API）"""
    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "created": 1700000000,
                "owned_by": "qwen",
                "permission": [],
            }
            for name in SUPPORTED_MODELS
        ],
    }


@app.post("/v1/chat/completions")
@app.post("/api/v1/chat")
async def chat_completions(request: Request):
    """
    兼容 OpenAI Chat Completions API 的语音识别端点。

    接受格式:
    {
        "model": "Qwen3-ASR-1.7B",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": "file:///path/to/audio.wav"}}
                ]
            }
        ]
    }
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="无效的 JSON 请求体")

    messages = body.get("messages", [])
    if not messages:
        raise HTTPException(status_code=400, detail="缺少 messages 字段")

    model_name = body.get("model", DEFAULT_MODEL)
    if "/" in model_name:
        model_name = model_name.split("/")[-1]

    audio_url = None
    for msg in messages:
        if isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if part.get("type") == "audio_url":
                    audio_url = part["audio_url"].get("url")

    if not audio_url:
        raise HTTPException(status_code=400, detail="未找到音频 URL")

    try:
        audio_input = audio_url
        tmp_file = None

        if audio_url.startswith("file://"):
            audio_input = audio_url[7:]
        elif audio_url.startswith("data:"):
            header, data = audio_url.split(",", 1)
            audio_bytes = base64.b64decode(data)
            suffix = ".wav"
            if "mp3" in header:
                suffix = ".mp3"
            elif "ogg" in header:
                suffix = ".ogg"
            tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            tmp_file.write(audio_bytes)
            tmp_file.close()
            audio_input = tmp_file.name

        result = transcribe_audio(model_name, audio_input)

        if tmp_file and os.path.exists(tmp_file.name):
            os.unlink(tmp_file.name)

        return {
            "id": "asr-001",
            "object": "chat.completion",
            "created": 1700000000,
            "model": SUPPORTED_MODELS.get(model_name, model_name),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"[{result['language']}] {result['text']}",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "asr_result": result,
        }

    except Exception as e:
        logger.error(f"转录失败: {e}")
        raise HTTPException(status_code=500, detail=f"转录失败: {str(e)}")


@app.post("/v1/audio/transcriptions")
async def audio_transcriptions(
    file: UploadFile = File(...),
    model: str = DEFAULT_MODEL,
    language: Optional[str] = None,
):
    """
    兼容 OpenAI Audio Transcriptions API（Whisper 风格）。

    用法:
        curl -X POST http://localhost:8000/v1/audio/transcriptions \\
            -F "file=@audio.wav" \\
            -F "model=Qwen3-ASR-1.7B"
    """
    try:
        model_name = model
        if "/" in model_name:
            model_name = model_name.split("/")[-1]

        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        content = await file.read()
        tmp.write(content)
        tmp.close()

        result = transcribe_audio(model_name, tmp.name)
        os.unlink(tmp.name)

        return {"text": result["text"], "language": result["language"]}

    except Exception as e:
        logger.error(f"转录失败: {e}")
        raise HTTPException(status_code=500, detail=f"转录失败: {str(e)}")


@app.post("/api/v1/models/load")
async def load_model_endpoint(request: Request):
    """兼容 LM Studio API 的模型加载端点"""
    try:
        body = await request.json()
        model_name = body.get("model", DEFAULT_MODEL)
    except Exception:
        model_name = DEFAULT_MODEL

    try:
        load_model(model_name)
        return {"status": "ok", "message": f"Model {model_name} loaded successfully"}
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)},
        )


@app.get("/health")
async def health():
    """健康检查"""
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "gpu": torch.cuda.get_device_name(0),
            "vram_total_gb": torch.cuda.get_device_properties(0).total_mem // (1024 ** 3),
            "vram_allocated_gb": torch.cuda.memory_allocated(0) // (1024 ** 3),
            "vram_reserved_gb": torch.cuda.memory_reserved(0) // (1024 ** 3),
        }
    return {
        "status": "ok",
        "engine": "pytorch-cuda",
        "backend": "qwen-asr",
        "gpu": gpu_info,
        "models": {name: name in _model_cache for name in SUPPORTED_MODELS},
    }


# ============================================================
# 入口
# ============================================================

def update_server_json(host: str, port: int, model_name: str = DEFAULT_MODEL):
    """更新 server.json 配置"""
    config = {
        "software": "Qwen3-ASR Server (PyTorch CUDA)",
        "host": f"http://127.0.0.1:{port}",
        "api_key": "sk-qwen3-asr-local",
        "model": SUPPORTED_MODELS.get(model_name, model_name),
        "models": list(SUPPORTED_MODELS.values()),
    }
    SERVER_CONFIG_PATH.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    )
    logger.info(f"已更新 server.json: {config['host']}")


def main():
    global DEFAULT_MODEL, _dtype

    parser = argparse.ArgumentParser(
        description="Qwen3-ASR 本地语音识别服务 (PyTorch CUDA)"
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="监听地址 (默认: 127.0.0.1)"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="监听端口 (默认: 8000)"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"默认模型 (默认: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="模型精度 (默认: bfloat16)。bfloat16 推荐用于 Ampere 及以上 GPU",
    )
    parser.add_argument(
        "--preload", action="store_true", help="启动时预加载默认模型"
    )
    args = parser.parse_args()

    # 设置 dtype
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    _dtype = dtype_map[args.dtype]

    DEFAULT_MODEL = args.model
    update_server_json(args.host, args.port, args.model)

    # 检查 CUDA
    _check_cuda()

    if args.preload:
        try:
            load_model(args.model)
        except Exception as e:
            logger.warning(f"预加载模型失败: {e}")
            logger.info("服务仍将启动，模型将在首次请求时加载")

    logger.info(f"🚀 Qwen3-ASR Server 启动中 (PyTorch CUDA)...")
    logger.info(f"   地址: http://{args.host}:{args.port}")
    logger.info(f"   默认模型: {args.model}")
    logger.info(f"   精度: {args.dtype}")
    logger.info(f"   可用模型: {', '.join(SUPPORTED_MODELS.keys())}")
    logger.info(f"   模型目录: {MODELS_DIR}")
    logger.info(f"   日志文件: {LOG_FILE}")
    logger.info(f"   API 端点:")
    logger.info(f"     GET  /v1/models")
    logger.info(f"     POST /v1/chat/completions  (OpenAI 兼容)")
    logger.info(f"     POST /v1/audio/transcriptions  (Whisper 兼容)")
    logger.info(f"     GET  /health")
    logger.info(f"")
    logger.info(f"💡 提示: 将 server.json 中的 software 改为你的客户端配置")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()