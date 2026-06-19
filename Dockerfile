# MisoTTS 8B (text-to-dialogue, Sesame CSM-style RVQ transformer) on ROCm.
#
# Base ships a ROCm build of PyTorch 2.4.0 (torch presents to the CUDA APIs as if
# it were CUDA, so device="cuda" works on AMD). MisoTTS pins torch==2.4.0 /
# torchaudio==2.4.0, so we match that exact version with the ROCm 2.4.0 image and
# must NOT let pip pull the CUDA wheels — the constraints file below pins both to
# the ROCm build already present. The hip assert is the safety net.
FROM rocm/pytorch:rocm6.3.4_ubuntu22.04_py3.10_pytorch_release_2.4.0

# git: clone MisoTTS + install the silentcipher git dependency. ffmpeg: encode
# mp3/opus/aac and pitch-preserving speed for the OpenAI-compatible endpoint.
# libsndfile1: soundfile (WAV/FLAC). MisoTTS needs no espeak — it has no G2P step.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Pin torch/torchaudio to the ROCm build already in the image so no MisoTTS
# dependency can drag in the CUDA wheels. `==2.4.0` matches the local
# `2.4.0+rocm...` version (PEP 440 ignores the local segment), satisfying the pin
# without a reinstall; a dependency that demanded a newer torch would error
# loudly here rather than silently swapping in a CUDA build.
RUN printf 'torch==2.4.0\ntorchaudio==2.4.0\n' > /tmp/torch-constraints.txt

# MisoTTS's dependencies minus torch/torchaudio (from the base image) and minus
# bitsandbytes: moshi_compat.patch_bitsandbytes_import_for_unquantized_layers
# routes bf16 (unquantized) layers through vanilla torch, so bitsandbytes is
# never imported for this image's bf16 inference — and its CUDA build has no
# place on ROCm. soundfile/fastapi/uvicorn are this service's own additions.
RUN pip install --no-cache-dir -c /tmp/torch-constraints.txt \
        tokenizers==0.21.0 \
        transformers==4.49.0 \
        huggingface_hub==0.28.1 \
        moshi==0.2.2 \
        torchtune==0.4.0 \
        torchao==0.9.0 \
        "silentcipher @ git+https://github.com/SesameAILabs/silentcipher@d46d7d0893a583d8968ab3a6626e2289faec9152" \
        soundfile "fastapi>=0.115" "uvicorn[standard]>=0.30"

RUN python -c "import torch; assert torch.version.hip, 'torch is not a ROCm build! hip=%r' % torch.version.hip; print('OK: torch', torch.__version__, 'hip', torch.version.hip)"

# MisoTTS ships as top-level modules (generator/models/moshi_compat/watermarking),
# imported by bare name — vendor the repo at a pinned commit and put it on
# PYTHONPATH rather than `pip install -e .` (which would also re-pin torch and
# pull bitsandbytes).
ARG MISO_COMMIT=cd7dde13dbfec33fd8321e6c34a43f86724a8bad
RUN git clone https://github.com/MisoLabsAI/MisoTTS.git /app/miso \
    && git -C /app/miso checkout "$MISO_COMMIT"

RUN useradd -m -u 1001 appuser
WORKDIR /app
COPY server.py /app/

# Weights at /hf (a persistent volume), outside ~/.cache (a writable tmpfs at
# runtime). A read-only rootfs needs every cache write redirected: ~/.cache holds
# the ROCm/HIP/MIOpen kernel caches (a failed write there can turn into a GPU
# hang); NUMBA_CACHE_DIR is required because librosa (pulled in by moshi /
# silentcipher) uses @jit(cache=True) and won't import without a writable cache.
# NO_TORCH_COMPILE=1 keeps MisoTTS off torch.compile / Triton, which is
# unreliable on ROCm and unnecessary for inference.
ENV PYTHONPATH=/app/miso \
    HF_HOME=/hf \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/xdg \
    MIOPEN_FIND_MODE=2 \
    MIOPEN_USER_DB_PATH=/tmp/miopen \
    MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen \
    NO_TORCH_COMPILE=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_DOWNLOAD_TIMEOUT=60 \
    MISO_TTS_REPO=MisoLabs/MisoTTS \
    MISO_SPEAKER=0 \
    MISO_DEVICE=cuda \
    MISO_MAX_AUDIO_MS=60000 \
    PORT=8000
RUN mkdir -p /hf && chown -R appuser:appuser /hf
USER appuser
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
