FROM runpod/worker-comfyui:5.10.0-base

# ابزارهای کامپایل لازم برای نصب insightface روی لینوکس
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# نصب پلاگین ComfyUI-ReActor و پیش‌نیازهای GPU
RUN git clone --depth=1 https://github.com/Gourieff/ComfyUI-ReActor.git /comfyui/custom_nodes/ComfyUI-ReActor && \
    pip install --no-cache-dir -r /comfyui/custom_nodes/ComfyUI-ReActor/requirements.txt && \
    pip install --no-cache-dir insightface onnxruntime-gpu

# اتصال پوشه مدل‌های insightface به Network Volume در RunPod
RUN rm -rf /comfyui/models/insightface && \
    ln -sfn /runpod-volume/models/insightface /comfyui/models/insightface
