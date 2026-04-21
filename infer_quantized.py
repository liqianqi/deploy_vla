"""
infer_quantized.py

方案三：使用 bitsandbytes 4-bit 量化在 Jetson AGX Orin 上加载 OpenVLA 并推理。
这是最快上手的方案，几乎不需要修改代码。

用法:
    # 基本推理测试（用随机图像）
    python deploy/infer_quantized.py --model_path <MODEL_DIR> --benchmark

    # 单张图像推理
    python deploy/infer_quantized.py --model_path <MODEL_DIR> --image_path <IMG> --instruction "pick up the cup"

    # 启动 REST API 服务
    python deploy/infer_quantized.py --model_path <MODEL_DIR> --serve --port 8000

依赖:
    pip install transformers torch bitsandbytes accelerate pillow
    # Jetson 上安装 bitsandbytes: pip install bitsandbytes (JetPack 6.x 已支持 aarch64)
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

PROMPT_TEMPLATE = "In: What action should the robot take to {instruction}?\nOut:"


def load_model(model_path: str, quantize_4bit: bool = True, quantize_8bit: bool = False):
    """Load OpenVLA model with optional quantization."""
    load_kwargs = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }

    if quantize_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        # bitsandbytes 量化模型必须在 from_pretrained 时就放到 GPU，之后不能再 .to(device)
        load_kwargs["device_map"] = {"": 0}
        print("[INFO] Loading model with 4-bit quantization (NF4)...")
    elif quantize_8bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        load_kwargs["device_map"] = {"": 0}
        print("[INFO] Loading model with 8-bit quantization...")
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16
        load_kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else None
        print("[INFO] Loading model in bfloat16 (no quantization)...")

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(model_path, **load_kwargs)

    dataset_stats_path = Path(model_path) / "dataset_statistics.json"
    if dataset_stats_path.exists():
        with open(dataset_stats_path, "r") as f:
            model.norm_stats = json.load(f)
        print(f"[INFO] Loaded dataset statistics: {list(model.norm_stats.keys())}")

    return model, processor


def predict_action(
    model, processor, image: Image.Image, instruction: str,
    unnorm_key: Optional[str] = None, device: str = "cuda"
) -> np.ndarray:
    """Run a single inference pass and return the predicted action."""
    prompt = PROMPT_TEMPLATE.format(instruction=instruction.lower())
    inputs = processor(prompt, image).to(device, dtype=torch.float16)
    action = model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
    return action


def benchmark(model, processor, device: str = "cuda", num_warmup: int = 3, num_runs: int = 20):
    """Benchmark inference latency with a dummy image."""
    dummy_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    instruction = "pick up the object"

    print(f"\n[BENCHMARK] Warming up ({num_warmup} runs)...")
    for _ in range(num_warmup):
        predict_action(model, processor, dummy_image, instruction, device=device)

    print(f"[BENCHMARK] Running {num_runs} iterations...")
    latencies = []
    for i in range(num_runs):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        action = predict_action(model, processor, dummy_image, instruction, device=device)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)
        if i == 0:
            print(f"  Sample action output: {action}")

    latencies = np.array(latencies)
    print(f"\n[RESULTS]")
    print(f"  Mean latency:   {latencies.mean():.1f} ms")
    print(f"  Median latency: {np.median(latencies):.1f} ms")
    print(f"  Std:            {latencies.std():.1f} ms")
    print(f"  Min:            {latencies.min():.1f} ms")
    print(f"  Max:            {latencies.max():.1f} ms")
    print(f"  Throughput:     {1000.0 / latencies.mean():.2f} Hz")

    if torch.cuda.is_available():
        mem_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
        mem_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
        print(f"\n[GPU MEMORY]")
        print(f"  Peak allocated: {mem_allocated:.2f} GB")
        print(f"  Peak reserved:  {mem_reserved:.2f} GB")


def serve(model, processor, host: str = "0.0.0.0", port: int = 8000, device: str = "cuda"):
    """Start a FastAPI REST server for inference."""
    import json_numpy
    json_numpy.patch()
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    app = FastAPI(title="OpenVLA Quantized Inference Server")

    @app.post("/act")
    async def act(payload: dict):
        image = Image.fromarray(np.array(payload["image"], dtype=np.uint8)).convert("RGB")
        instruction = payload["instruction"]
        unnorm_key = payload.get("unnorm_key", None)
        action = predict_action(model, processor, image, instruction, unnorm_key, device)
        return JSONResponse(content={"action": action.tolist()})

    @app.get("/health")
    async def health():
        return {"status": "ok", "device": device, "cuda_available": torch.cuda.is_available()}

    print(f"[SERVER] Starting on {host}:{port}")
    uvicorn.run(app, host=host, port=port)


def main():
    parser = argparse.ArgumentParser(description="OpenVLA Quantized Inference for Jetson")
    parser.add_argument("--model_path", type=str, required=True, help="Path to fine-tuned OpenVLA model")
    parser.add_argument("--no_quantize", action="store_true", help="Disable quantization (use bf16)")
    parser.add_argument("--quantize_8bit", action="store_true", help="Use 8-bit instead of 4-bit")
    parser.add_argument("--image_path", type=str, default=None, help="Path to input image")
    parser.add_argument("--instruction", type=str, default="pick up the object", help="Task instruction")
    parser.add_argument("--unnorm_key", type=str, default=None, help="Dataset key for action unnormalization")
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark")
    parser.add_argument("--serve", action="store_true", help="Start REST API server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")

    quantize_4bit = not args.no_quantize and not args.quantize_8bit
    model, processor = load_model(args.model_path, quantize_4bit=quantize_4bit, quantize_8bit=args.quantize_8bit)

    if args.benchmark:
        benchmark(model, processor, device=device)
    elif args.serve:
        serve(model, processor, host=args.host, port=args.port, device=device)
    elif args.image_path:
        image = Image.open(args.image_path).convert("RGB")
        action = predict_action(model, processor, image, args.instruction, args.unnorm_key, device)
        print(f"[RESULT] Predicted action: {action}")
    else:
        print("[WARN] No action specified. Use --benchmark, --serve, or --image_path.")
        print("  Running quick test with random image...")
        dummy_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        action = predict_action(model, processor, dummy_image, args.instruction, device=device)
        print(f"[RESULT] Predicted action: {action}")


if __name__ == "__main__":
    main()
