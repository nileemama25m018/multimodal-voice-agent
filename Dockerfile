# GPU benchmark image (benchmarks/bench_gpu.py). Needs an NVIDIA GPU with 2 x ~8 GB, or set the devices below.
#   docker build -t voice-agent .
#   docker run --gpus all -v hf_cache:/root/.cache/huggingface voice-agent
# The local Mac app (Pipecat + MLX) is not containerised: MLX only runs on Apple Silicon.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-gpu.txt .
RUN pip install --no-cache-dir -r requirements-gpu.txt
COPY . .

CMD ["python", "-m", "benchmarks.bench_gpu", "--core50"]
