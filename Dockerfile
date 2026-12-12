FROM runpod/worker-comfyui:5.10.0-base

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth=1 https://codeberg.org/Gourieff/comfyui-reactor-node.git /comfyui/custom_nodes/comfyui-reactor-node

RUN set -eux; \
    cat /start.sh || true; \
    PY=$(which python3); \
    for cand in /comfyui/venv/bin/python /opt/venv/bin/python /venv/bin/python; do \
        if [ -x "$cand" ]; then PY="$cand"; break; fi; \
    done; \
    echo "USING_PYTHON=$PY"; \
    "$PY" -m pip install --no-cache-dir -r /comfyui/custom_nodes/comfyui-reactor-node/requirements.txt; \
    "$PY" -m pip install --no-cache-dir insightface onnxruntime-gpu

RUN mkdir -p /runpod-volume/models/insightface /comfyui/models && \
    rm -rf /comfyui/models/insightface && \
    ln -sfn /runpod-volume/models/insightface /comfyui/models/insightface

RUN set -eux; \
    PY=$(which python3); \
    for cand in /comfyui/venv/bin/python /opt/venv/bin/python /venv/bin/python; do \
        if [ -x "$cand" ]; then PY="$cand"; break; fi; \
    done; \
    "$PY" -c "import os, sys, importlib.util; \
os.chdir('/comfyui'); \
sys.argv = ['main.py', '--cpu']; \
sys.path.insert(0, '/comfyui'); \
import insightface, onnxruntime, cv2; \
print('CORE_LIBS_OK:', insightface.__version__, onnxruntime.__version__); \
p = '/comfyui/custom_nodes/comfyui-reactor-node/__init__.py'; \
spec = importlib.util.spec_from_file_location('comfyui_reactor_node', p); \
mod = importlib.util.module_from_spec(spec); \
sys.modules['comfyui_reactor_node'] = mod; \
spec.loader.exec_module(mod); \
nodes = getattr(mod, 'NODE_CLASS_MAPPINGS', {}); \
print('LOADED_NODES:', list(nodes.keys())); \
assert 'ReActorFaceSwap' in nodes, 'ReActorFaceSwap not registered'; \
print('INPUT_TYPES:', nodes['ReActorFaceSwap'].INPUT_TYPES())"
