FROM runpod/worker-comfyui:5.10.0-base

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 1. ReActor FaceSwap
RUN git clone --depth=1 https://codeberg.org/Gourieff/comfyui-reactor-node.git /comfyui/custom_nodes/comfyui-reactor-node

RUN /opt/venv/bin/python -m pip install --no-cache-dir -r /comfyui/custom_nodes/comfyui-reactor-node/requirements.txt && \
    /opt/venv/bin/python -m pip install --no-cache-dir insightface onnxruntime-gpu && \
    (/opt/venv/bin/python -m pip uninstall -y onnxruntime || true) && \
    /opt/venv/bin/python -m pip install --no-cache-dir --force-reinstall --no-deps onnxruntime-gpu

# 2. Fooocus Inpaint Nodes (Acly)
RUN git clone --depth=1 https://github.com/Acly/comfyui-inpaint-nodes.git /comfyui/custom_nodes/comfyui-inpaint-nodes && \
    if [ -f /comfyui/custom_nodes/comfyui-inpaint-nodes/requirements.txt ]; then \
        /opt/venv/bin/python -m pip install --no-cache-dir -r /comfyui/custom_nodes/comfyui-inpaint-nodes/requirements.txt; \
    fi

# 3. Symlink model folders to /runpod-volume
RUN mkdir -p /runpod-volume/models/insightface /runpod-volume/models/inpaint /runpod-volume/models/facerestore_models /comfyui/models && \
    rm -rf /comfyui/models/insightface /comfyui/models/inpaint /comfyui/models/facerestore_models && \
    ln -sfn /runpod-volume/models/insightface /comfyui/models/insightface && \
    ln -sfn /runpod-volume/models/inpaint /comfyui/models/inpaint && \
    ln -sfn /runpod-volume/models/facerestore_models /comfyui/models/facerestore_models

# 4. Auto Clothes Mask (SegFormer offline)
RUN mkdir -p /comfyui/custom_nodes/auto_clothes_mask /comfyui/models/segformer_clothes
COPY auto_clothes_mask.py /comfyui/custom_nodes/auto_clothes_mask/__init__.py
RUN /opt/venv/bin/python -c "from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation; \
m='mattmdjaga/segformer_b2_clothes'; d='/comfyui/models/segformer_clothes'; \
AutoImageProcessor.from_pretrained(m).save_pretrained(d); \
AutoModelForSemanticSegmentation.from_pretrained(m).save_pretrained(d)"

# 5. Build-time verification of all three plugins (supports both legacy & ComfyUI V3 comfy_entrypoint)
RUN /opt/venv/bin/python -c "import os, sys, importlib.util, asyncio, inspect, torch; \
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
p3 = '/comfyui/custom_nodes/comfyui-inpaint-nodes/__init__.py'; \
s3 = importlib.util.spec_from_file_location('comfyui_inpaint_nodes', p3, submodule_search_locations=['/comfyui/custom_nodes/comfyui-inpaint-nodes']); \
m3 = importlib.util.module_from_spec(s3); sys.modules['comfyui_inpaint_nodes'] = m3; s3.loader.exec_module(m3); \
inpaint_map = getattr(m3, 'NODE_CLASS_MAPPINGS', None); \
ep = getattr(m3, 'comfy_entrypoint', None); \
assert inpaint_map or ep, dir(m3); \
res = ep() if (not inpaint_map and ep) else None; \
ext = asyncio.run(res) if inspect.isawaitable(res) else res; \
nres = ext.get_node_list() if ext is not None else []; \
nodes = asyncio.run(nres) if inspect.isawaitable(nres) else nres; \
inpaint_names = sorted(list(inpaint_map.keys())) if inpaint_map else sorted([getattr(n, '__name__', str(n)) for n in nodes]); \
assert len(inpaint_names) > 0, 'No inpaint nodes found'; \
dummy = torch.zeros((1, 128, 128, 3), dtype=torch.float32); \
(mask,) = m2.NODE_CLASS_MAPPINGS['AutoClothesMask']().segment(dummy); \
(out,) = m2.NODE_CLASS_MAPPINGS['SoftMaskBlend']().blend(dummy, dummy, mask); \
print('ALL_NODES_OK:', list(m2.NODE_CLASS_MAPPINGS.keys()), 'INPAINT_NODES:', inpaint_names)"
