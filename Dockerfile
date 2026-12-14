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

# 2. Fooocus Inpaint + Inpaint Crop & Stitch + ComfyUI-GGUF
RUN git clone --depth=1 https://github.com/Acly/comfyui-inpaint-nodes.git /comfyui/custom_nodes/comfyui-inpaint-nodes && \
    if [ -f /comfyui/custom_nodes/comfyui-inpaint-nodes/requirements.txt ]; then \
        /opt/venv/bin/python -m pip install --no-cache-dir -r /comfyui/custom_nodes/comfyui-inpaint-nodes/requirements.txt; \
    fi && \
    git clone --depth=1 https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch.git /comfyui/custom_nodes/ComfyUI-Inpaint-CropAndStitch && \
    if [ -f /comfyui/custom_nodes/ComfyUI-Inpaint-CropAndStitch/requirements.txt ]; then \
        /opt/venv/bin/python -m pip install --no-cache-dir -r /comfyui/custom_nodes/ComfyUI-Inpaint-CropAndStitch/requirements.txt; \
    fi && \
    git clone --depth=1 https://github.com/city96/ComfyUI-GGUF.git /comfyui/custom_nodes/ComfyUI-GGUF && \
    if [ -f /comfyui/custom_nodes/ComfyUI-GGUF/requirements.txt ]; then \
        /opt/venv/bin/python -m pip install --no-cache-dir -r /comfyui/custom_nodes/ComfyUI-GGUF/requirements.txt; \
    fi

# 2b. Stage /runpod-volume/*.gguf sequentially to local /tmp/gguf_cache before mmap
RUN printf '%s\n' \
    "import os, shutil, time, gguf" \
    "if not getattr(gguf.GGUFReader, '_local_cache_patched', False):" \
    "    _orig_init = gguf.GGUFReader.__init__" \
    "    def _staged_init(self, path, *args, **kwargs):" \
    "        try:" \
    "            p = os.fspath(path)" \
    "            rp = os.path.realpath(p)" \
    "            mode = kwargs.get('mode', args[0] if args else 'r')" \
    "            if mode == 'r' and (p.startswith('/runpod-volume/') or rp.startswith('/runpod-volume/')):" \
    "                cd = '/tmp/gguf_cache'" \
    "                os.makedirs(cd, exist_ok=True)" \
    "                lp = os.path.join(cd, os.path.basename(rp))" \
    "                sz = os.path.getsize(rp)" \
    "                if not (os.path.exists(lp) and os.path.getsize(lp) == sz):" \
    "                    if shutil.disk_usage(cd).free >= sz + 512 * 1024 * 1024:" \
    "                        t0 = time.time()" \
    "                        tp = lp + '.part'" \
    "                        try:" \
    "                            with open(rp, 'rb') as s, open(tp, 'wb') as d:" \
    "                                shutil.copyfileobj(s, d, 32 * 1024 * 1024)" \
    "                            os.replace(tp, lp)" \
    "                            print(f'[gguf-cache] staged {os.path.basename(rp)} ({sz/1e9:.2f}GB) in {time.time()-t0:.1f}s', flush=True)" \
    "                        except Exception:" \
    "                            if os.path.exists(tp): os.remove(tp)" \
    "                            raise" \
    "                if os.path.exists(lp) and os.path.getsize(lp) == sz:" \
    "                    path = lp" \
    "        except Exception as e:" \
    "            print(f'[gguf-cache] fallback: {e}', flush=True)" \
    "        return _orig_init(self, path, *args, **kwargs)" \
    "    gguf.GGUFReader.__init__ = _staged_init" \
    "    gguf.GGUFReader._local_cache_patched = True" \
    > /comfyui/custom_nodes/ComfyUI-GGUF/gguf_local_cache.py && \
    printf '\nfrom . import gguf_local_cache\n' >> /comfyui/custom_nodes/ComfyUI-GGUF/__init__.py

# 3. Symlink custom model folders to /runpod-volume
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

# 5. Build-time verification of all plugins (legacy & V3 comfy_entrypoint)
RUN printf '%s\n' \
    "import os, sys, importlib.util, asyncio, inspect, gguf" \
    "os.chdir('/comfyui'); sys.path.insert(0, '/comfyui'); sys.argv = ['main.py', '--cpu']" \
    "import comfy.options; comfy.options.enable_args_parsing()" \
    "import comfy.cli_args; comfy.cli_args.args.cpu = True" \
    "def load_mod(name, path):" \
    "    d = os.path.dirname(path)" \
    "    s = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[d])" \
    "    m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m)" \
    "    mp = getattr(m, 'NODE_CLASS_MAPPINGS', None)" \
    "    if mp: return sorted(mp.keys())" \
    "    ep = getattr(m, 'comfy_entrypoint', None)" \
    "    assert ep, f'{name} has no nodes'" \
    "    r = ep(); ext = asyncio.run(r) if inspect.isawaitable(r) else r" \
    "    nr = ext.get_node_list(); ns = asyncio.run(nr) if inspect.isawaitable(nr) else nr" \
    "    return sorted(getattr(n, '__name__', str(n)) for n in ns)" \
    "n1 = load_mod('comfyui_reactor_node', '/comfyui/custom_nodes/comfyui-reactor-node/__init__.py')" \
    "assert 'ReActorFaceSwap' in n1" \
    "n2 = load_mod('auto_clothes_mask', '/comfyui/custom_nodes/auto_clothes_mask/__init__.py')" \
    "assert 'AutoClothesMask' in n2 and 'SoftMaskBlend' in n2" \
    "n3 = load_mod('comfyui_inpaint_nodes', '/comfyui/custom_nodes/comfyui-inpaint-nodes/__init__.py')" \
    "n4 = load_mod('inpaint_cropandstitch', '/comfyui/custom_nodes/ComfyUI-Inpaint-CropAndStitch/__init__.py')" \
    "n5 = load_mod('comfyui_gguf', '/comfyui/custom_nodes/ComfyUI-GGUF/__init__.py')" \
    "assert len(n3) > 0 and len(n4) > 0 and any('GGUF' in x for x in n5)" \
    "assert getattr(gguf.GGUFReader, '_local_cache_patched', False), 'GGUF local cache patch not active'" \
    "print('ALL_OK | CROP_STITCH:', n4, '| GGUF:', n5)" \
    | /opt/venv/bin/python
