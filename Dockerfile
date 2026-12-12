FROM runpod/worker-comfyui:5.10.0-base

# ابزارهای کامپایل و کتابخانه‌های سیستمی لازم برای insightface و OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# کلون کردن مخزن Codeberg (نسخه بدون فیلتر) و نصب پیش‌نیازهای GPU
RUN git clone --depth=1 https://codeberg.org/Gourieff/comfyui-reactor-node.git /comfyui/custom_nodes/comfyui-reactor-node && \
    pip install --no-cache-dir -r /comfyui/custom_nodes/comfyui-reactor-node/requirements.txt && \
    pip install --no-cache-dir insightface onnxruntime-gpu

# اتصال پوشه مدل‌های insightface به Network Volume در RunPod
RUN mkdir -p /comfyui/models && \
    rm -rf /comfyui/models/insightface && \
    ln -sfn /runpod-volume/models/insightface /comfyui/models/insightface
