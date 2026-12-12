FROM runpod/worker-comfyui:5.10.0-base

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth=1 https://codeberg.org/Gourieff/comfyui-reactor-node.git /comfyui/custom_nodes/comfyui-reactor-node

RUN /opt/venv/bin/python -m pip install --no-cache-dir -r /comfyui/custom_nodes/comfyui-reactor-node/requirements.txt && \
    /opt/venv/bin/python -m pip install --no-cache-dir insightface onnxruntime-gpu && \
    (/opt/venv/bin/python -m pip uninstall -y onnxruntime || true) && \
    /opt/venv/bin/python -m pip install --no-cache-dir --force-reinstall --no-deps onnxruntime-gpu

RUN mkdir -p /runpod-volume/models/insightface /comfyui/models && \
    rm -rf /comfyui/models/insightface && \
    ln -sfn /runpod-volume/models/insightface /comfyui/models/insightface

# نصب نود اختصاصی ماسک خودکار لباس و ذخیره آفلاین مدل سبک SegFormer (~100MB)
RUN mkdir -p /comfyui/custom_nodes/auto_clothes_mask /comfyui/models/segformer_clothes
COPY auto_clothes_mask.py /comfyui/custom_nodes/auto_clothes_mask/__init__.py
RUN /opt/venv/bin/python -c "from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation; \
m='mattmdjaga/segformer_b2_clothes'; d='/comfyui/models/segformer_clothes'; \
AutoImageProcessor.from_pretrained(m).save_pretrained(d); \
AutoModelForSemanticSegmentation.from_pretrained(m).save_pretrained(d)"

# تست رایگان لود شدن هر دو پلاگین و اجرای واقعی AutoClothesMask در GitHub Actions
RUN /opt/venv/bin/python -c "import os, sys, importlib.util, torch; \
os.chdir('/comfyui'); \
sys.path.insert(0, '/comfyui'); \
sys.argv = ['main.py', '--cpu']; \
import comfy.options; \
comfy.options.enable_args_parsing(); \
import comfy.cli_args; \
comfy.cli_args.args.cpu = True; \
p1 = '/comfyui/custom_nodes/comfyui-reactor-node/__init__.py'; \
s1 = importlib.util.spec_from_file_location('comfyui_reactor_node', p1); \
m1 = importlib.util.module_from_spec(s1); sys.modules['comfyui_reactor_node'] = m1; s1.loader.exec_module(m1); \
assert 'ReActorFaceSwap' in m1.NODE_CLASS_MAPPINGS; \
p2 = '/comfyui/custom_nodes/auto_clothes_mask/__init__.py'; \
s2 = importlib.util.spec_from_file_location('auto_clothes_mask', p2); \
m2 = importlib.util.module_from_spec(s2); sys.modules['auto_clothes_mask'] = m2; s2.loader.exec_module(m2); \
assert 'AutoClothesMask' in m2.NODE_CLASS_MAPPINGS and 'SoftMaskBlend' in m2.NODE_CLASS_MAPPINGS; \
dummy = torch.zeros((1, 128, 128, 3), dtype=torch.float32); \
(mask,) = m2.NODE_CLASS_MAPPINGS['AutoClothesMask']().segment(dummy); \
(out,) = m2.NODE_CLASS_MAPPINGS['SoftMaskBlend']().blend(dummy, dummy, mask); \
print('ALL_NODES_OK:', list(m2.NODE_CLASS_MAPPINGS.keys()), mask.shape, out.shape)"
