# syntax=docker/dockerfile:1
# causal-conv1d (github.com/Dao-AILab/causal-conv1d), the other fast kernel the Qwen3.5 readers ask for. Its published
# wheels stop at torch 2.10 (GitHub release v1.7.0) and torch 2.12 (Hugging Face kernels-community/causal-conv1d), and
# the worker runs torch 2.14.1+cu130, so its published v1.7.0 source is compiled here with its own setup.py and default
# GPU targets (sm_80 covers the 8.6 and 8.9 cards), against the exact torch in requirements.lock, in NVIDIA's CUDA 13.0
# build image. Only the finished wheel goes into the worker image.
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04 AS conv1d
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
COPY requirements.lock /opt/requirements.lock
RUN uv venv -q -p 3.12 --seed /opt/b && uv pip install --no-cache -p /opt/b/bin/python --index-url https://pypi.org/simple \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match -c /opt/requirements.lock \
      "$(grep -E '^torch==' /opt/requirements.lock)" setuptools packaging ninja wheel
ADD --checksum=sha256:3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b \
    https://files.pythonhosted.org/packages/f4/d1/eba27735f31bd5527d39a3c7f693e6ded7b844cab275db719a15ad37b6cd/causal_conv1d-1.7.0.tar.gz /tmp/causal_conv1d-1.7.0.tar.gz
RUN CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=4 /opt/b/bin/python -m pip wheel --no-build-isolation --no-deps -w /wheels \
      /tmp/causal_conv1d-1.7.0.tar.gz && ls /wheels/causal_conv1d-1.7.0-*.whl

# Base image of the cloud worker: only open-source parts (no Labprint code, no model weights; boot.py fetches those
# from R2 when a worker starts). Same package versions as demo_live/mac/setup_cuda.sh (the CUDA port that matched the
# Mac) and, for the rest of the chain, the Mac's own venv. Built on GitHub Actions, never on the Mac.
# mmcv-full 1.7.2 for HOI-DETR (/opt/hoi below). OpenMMLab's ready-made wheels stop at PyTorch 2.0 / CUDA 11.8, which has
# no code for 50 series cards ("no kernel image is available"). PyTorch 2.14.1+cu130 runs on
# the 30, 40 and 50 series, so mmcv's published source is compiled against it: sm_80 covers 8.6 and 8.9, sm_90 the H100,
# sm_120 the 50 series. That PyTorch's headers need C++20; mmcv's setup.py asks for 17.
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04 AS mmcv
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
RUN uv venv -q -p 3.10 --seed /opt/b && uv pip install --no-cache -p /opt/b/bin/python --index-url https://pypi.org/simple \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
      torch==2.14.1+cu130 "numpy<2" "setuptools>=77.0.3,<81" wheel ninja packaging
ADD --checksum=sha256:aa276a2c68fa84db9bbcdcf6ae941e30f0cb4a7f175bd283516669e00bab3759 \
    https://files.pythonhosted.org/packages/c9/cc/21ba65de872f57418d8b233c718cddb6f55f86ef1aa399141344887c052c/mmcv-full-1.7.2.tar.gz /tmp/mmcv.tar.gz
RUN mkdir /tmp/mmcv && tar xzf /tmp/mmcv.tar.gz -C /tmp/mmcv --strip-components=1 && cd /tmp/mmcv && \
    sed -i 's/-std=c++17/-std=c++20/' setup.py && \
    MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;9.0;12.0" MAX_JOBS=4 \
      /opt/b/bin/python -m pip wheel --no-build-isolation --no-deps -w /wheels . && ls /wheels/mmcv_full-1.7.2-*.whl

FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_LINK_MODE=copy
# libgles2: MediaPipe's segmenter (the face blur) loads libGLESv2 even on the processor. The rest: what Gyroflow's Linux build (unpacked from the bundle by boot.py, run with Qt offscreen) loads from
# the system rather than its own lib/ folder: fonts, EGL/OpenGL, Vulkan and OpenCL loaders, xkbcommon, D-Bus, LLVM's libc++
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git curl ca-certificates rsync libgl1 libglib2.0-0 \
      libgomp1 libgles2 libfontconfig1 libfreetype6 libegl1 libopengl0 libvulkan1 ocl-icd-libopencl1 libxkbcommon0 libdbus-1-3 libc++1 \
      && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV MAC_TRACK_HOME=/opt/mt
WORKDIR /opt/mt
# Same packages as before, frozen in requirements.lock (uv pip compile of requirements.in for linux x86_64), and split
# into several layers instead of one 3.7 GB layer: a new machine downloads and unpacks them side by side, and layers
# that did not change keep their digest between builds (registry build cache), so a machine that has any earlier
# version only pulls what changed. Largest and most stable first.
COPY requirements.lock /opt/requirements.lock
ENV UVI="--no-cache --no-deps -p /opt/venv/bin/python --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match"
RUN uv venv -q -p 3.12 /opt/venv && uv pip install $UVI $(grep -E '^nvidia-cudnn' /opt/requirements.lock)
RUN uv pip install $UVI $(grep -E '^nvidia-(cublas|nccl)' /opt/requirements.lock)
RUN uv pip install $UVI $(grep -E '^nvidia-' /opt/requirements.lock | grep -vE '^nvidia-(cudnn|cublas|nccl)')
RUN uv pip install $UVI $(grep -E '^(torch|torchvision|triton)==' /opt/requirements.lock)
RUN uv pip sync --no-cache -p /opt/venv/bin/python --index-url https://pypi.org/simple \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match /opt/requirements.lock
# Optional spoken-note inference uses the existing numpy/av/tokenizers/ORT stack.
# Do not install CPU onnxruntime over the GPU runtime used by face redaction.
COPY requirements-audio.txt /opt/requirements-audio.txt
RUN uv pip install --no-cache --no-deps -p /opt/venv/bin/python -r /opt/requirements-audio.txt
# The readers' fast kernels (requirements-speed.txt, and the causal-conv1d wheel built above), and the GPU face blur's
# YuNet converter (requirements-blur-gpu.txt, labnotes/blur_gpu.py; used only when a job asks for options.blur_backend
# "cuda"). --no-deps: torch, triton, transformers, einops and numpy stay the lock's.
COPY requirements-speed.txt requirements-blur-gpu.txt /opt/
COPY --from=conv1d /wheels /opt/wheels
RUN uv pip install --no-cache --no-deps -p /opt/venv/bin/python --require-hashes -r /opt/requirements-speed.txt && \
    uv pip install --no-cache --no-deps -p /opt/venv/bin/python -r /opt/requirements-blur-gpu.txt /opt/wheels/causal_conv1d-1.7.0-*.whl && \
    rm -rf /opt/wheels
# Meta's SAM 3.1 code and EdgeTAM at the commits setup_cuda.sh uses (EdgeTAM with its perceiver fix); roboflow trackers
RUN mkdir sam3 && cd sam3 && git init -q && git remote add origin https://github.com/facebookresearch/sam3.git && \
    git fetch -q --depth 1 origin 31cb7e624e4fe95301b1be1d4e809111593d2e45 && git checkout -q FETCH_HEAD && rm -rf .git && cd .. && \
    /opt/venv/bin/python -c "import site; open(site.getsitepackages()[0] + '/sam3-repo.pth', 'w').write('/opt/mt/sam3\n')" && \
    mkdir EdgeTAM && cd EdgeTAM && git init -q && git remote add origin https://github.com/facebookresearch/EdgeTAM.git && \
    git fetch -q --depth 1 origin 7711e012a30a2402c4eaab637bdb00a521302c91 && git checkout -q FETCH_HEAD && rm -rf .git && \
    sed -i 's/expand(B, -1, -1).view(-1, 1, C)/expand(B, -1, -1).reshape(-1, 1, C)/' sam2/modeling/perceiver.py && \
    grep -q 'expand(B, -1, -1).reshape(-1, 1, C)' sam2/modeling/perceiver.py && cd .. && \
    uv pip install --no-cache -q --no-deps --target pk_trackers -p /opt/venv/bin/python trackers && \
    /opt/venv/bin/python -c "import torch, sam3, rfdetr, transformers, cv2, mediapipe, rapidocr, runpod, uniface, rtmlib, onnxruntime as o; \
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule; \
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update; import onnx2torch; \
assert 'CUDAExecutionProvider' in o.get_available_providers(), o.get_available_providers(); print('ok', torch.__version__, o.__version__)"
# HOI-DETR (github.com/AhmadDarKhalil/HOI-DETR, lean.sh TRANSFERS=1) in its own Python 3.10 venv: it needs mmcv-full
# 1.x, built above for the same PyTorch and CUDA as the main venv, so it runs on every card the main venv does. Its weights
# come from R2 like the others (models/hoidetr/, boot.py links them).
COPY --from=mmcv /wheels /opt/wheels-hoi
RUN uv venv -q -p 3.10 /opt/hoi && uv pip install --no-cache -p /opt/hoi/bin/python --index-url https://pypi.org/simple \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
      torch==2.14.1+cu130 torchvision==0.29.1+cu130 "numpy<2" "setuptools>=77.0.3,<81" wheel
RUN uv pip install --no-cache -p /opt/hoi/bin/python --index-url https://pypi.org/simple \
      /opt/wheels-hoi/mmcv_full-1.7.2-*.whl \
      timm==0.6.13 fairscale==0.4.6 scipy yapf==0.40.1 opencv-python-headless==4.11.0.86 pycocotools addict terminaltables \
      pillow packaging fvcore einops matplotlib "numpy<2" && \
    mkdir /opt/hoi/HOI-DETR && cd /opt/hoi/HOI-DETR && git init -q && \
    git remote add origin https://github.com/AhmadDarKhalil/HOI-DETR.git && \
    git fetch -q --depth 1 origin 1b367292f3833afd64a204bd4d9d84519541d035 && git checkout -q FETCH_HEAD && rm -rf .git && \
    uv pip install --no-cache -q -p /opt/hoi/bin/python --no-build-isolation --no-deps -e . && \
    /opt/hoi/bin/python -c "import torch, mmcv, mmcv.ops; print('hoi ok', torch.__version__, mmcv.__version__)"
COPY boot.py storage.py model_cache.py bake_models.py /opt/
ENV PATH=/opt/venv/bin:$PATH LABPRINT_PY=/opt/venv/bin/python LABPRINT_REPO=/opt/labprint HOI_PY=/opt/hoi/bin/python HOI_HOME=/opt/hoi \
    SAM31_CKPT=/opt/mt/models/sam3.1/sam3.1_multiplex.pt RFDETR_PTH=/opt/mt/models/rfdetr-a602804c.pth \
    LABPRINT_DEVICE=cuda MAC_DETECTOR=torch
CMD ["python", "-u", "/opt/boot.py"]
