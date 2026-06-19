"""MisoTTS 8B as a small HTTP service (native + OpenAI-compatible).

MisoTTS is a ~8B text-to-dialogue RVQ transformer (Sesame CSM-style) with a Mimi
audio codec at 24 kHz. The model loads once at startup and stays warm on the GPU.
It is large and autoregressive, so generation is serialized: one request runs on
the GPU at a time (a second concurrent request would otherwise OOM a 24 GB card).

Voices are integer *speaker* ids rather than named presets. OpenAI voice names are
mapped onto a couple of known-good speakers; a bare integer string ("0", "1", …)
is also accepted and passed straight through.
"""

from __future__ import annotations

import asyncio
import io
import os
import subprocess
from contextlib import asynccontextmanager

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

# Mimi codec sample rate — fixed at 24 kHz (matches Segment.audio in MisoTTS).
SAMPLE_RATE = 24000

REPO = os.environ.get("MISO_TTS_REPO", "MisoLabs/MisoTTS")
DEVICE = os.environ.get("MISO_DEVICE", "cuda")
DEFAULT_SPEAKER = int(os.environ.get("MISO_SPEAKER", "0"))
# Upper bound on generated audio per request (the model stops earlier when the
# utterance is done). Longer caps cost more VRAM and time.
DEFAULT_MAX_AUDIO_MS = float(os.environ.get("MISO_MAX_AUDIO_MS", "60000"))

# OpenAI voice names → MisoTTS speaker ids. The model's dialogue examples use
# speakers 0 and 1; we spread the OpenAI names across those two so existing
# OpenAI client code resolves to a valid speaker. Pass a bare int ("0"/"1"/…) to
# address a speaker directly.
OPENAI_SPEAKER_MAP = {
    "alloy": 0, "nova": 0, "shimmer": 0, "coral": 0, "sage": 0, "fable": 0,
    "echo": 1, "onyx": 1, "ash": 1, "ballad": 1, "verse": 1,
}

SUPPORTED_FORMATS = {"mp3", "opus", "aac", "flac", "wav", "pcm"}

# Loaded MisoTTS generator (set in lifespan). One model, one GPU, one at a time.
_state: dict[str, object] = {}
_gpu_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Imported here (not at module load) so the heavy weights only load when the
    # server actually starts, and `import server` stays cheap for tooling.
    from generator import load_miso_8b

    gen = load_miso_8b(device=DEVICE, model_path_or_repo_id=REPO, dtype=torch.bfloat16)
    sr = int(getattr(gen, "sample_rate", SAMPLE_RATE))
    if sr != SAMPLE_RATE:
        # Keep encode/resample assumptions honest if a future codec changes rate.
        raise RuntimeError(f"unexpected MisoTTS sample rate {sr}, expected {SAMPLE_RATE}")
    _state["gen"] = gen
    yield
    _state.clear()


app = FastAPI(title="MisoTTS 8B (ROCm)", lifespan=lifespan)


def resolve_speaker(voice: str | int | None) -> int:
    """Map an OpenAI voice name onto a MisoTTS speaker id, accept a bare integer,
    or fall back to the configured default. Raises 400 on an unknown name."""
    if voice is None or voice == "":
        return DEFAULT_SPEAKER
    if isinstance(voice, int):
        return voice
    v = str(voice).strip().lower()
    if v.lstrip("-").isdigit():
        return int(v)
    mapped = OPENAI_SPEAKER_MAP.get(v)
    if mapped is not None:
        return mapped
    raise HTTPException(
        status_code=400,
        detail=f"unknown voice {voice!r}; use a speaker integer or one of {sorted(OPENAI_SPEAKER_MAP)}",
    )


def synthesize(text: str, speaker: int, max_audio_ms: float, temperature: float, topk: int) -> np.ndarray:
    """Run MisoTTS and return its mono float32 waveform (no audio context)."""
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="text/input must not be empty")
    gen = _state.get("gen")
    if gen is None:
        raise HTTPException(status_code=503, detail="model still loading")
    audio = gen.generate(
        text=text,
        speaker=speaker,
        context=[],
        max_audio_length_ms=max_audio_ms,
        temperature=temperature,
        topk=topk,
    )
    return audio.detach().to(torch.float32).cpu().numpy()


def _ffmpeg(wav_bytes: bytes, args: list[str]) -> bytes:
    """Pipe a WAV through ffmpeg to the requested encoding (no temp files, so it
    works on a read-only root filesystem)."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", *args, "pipe:1"],
        input=wav_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail=f"ffmpeg failed: {proc.stderr.decode('utf-8', 'replace')[:500]}",
        )
    return proc.stdout


def _atempo_chain(speed: float) -> str:
    """Build an ffmpeg `atempo` filter chain for a pitch-preserving speed change.
    A single `atempo` only spans 0.5–2.0, so factors outside that are composed."""
    speed = max(0.25, min(4.0, speed))
    factors: list[float] = []
    s = speed
    while s > 2.0:
        factors.append(2.0)
        s /= 2.0
    while s < 0.5:
        factors.append(0.5)
        s /= 0.5
    factors.append(s)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def encode_audio(wav: np.ndarray, fmt: str, speed: float = 1.0) -> tuple[bytes, str]:
    """Encode a mono float32 waveform to the requested format; return (bytes, mime).

    A canonical WAV is rendered once; a non-unity `speed` is applied as a
    pitch-preserving ffmpeg `atempo` pass (MisoTTS has no native speed control),
    then the result is transcoded to the target container.
    """
    fmt = fmt.lower()
    if fmt not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported format {fmt!r}; one of {sorted(SUPPORTED_FORMATS)}",
        )
    buf = io.BytesIO()
    sf.write(buf, wav, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()
    if abs(speed - 1.0) > 1e-3:
        wav_bytes = _ffmpeg(wav_bytes, ["-filter:a", _atempo_chain(speed), "-f", "wav"])

    if fmt == "wav":
        return wav_bytes, "audio/wav"
    if fmt == "pcm":  # raw signed 16-bit LE, 24 kHz mono, no header
        return _ffmpeg(wav_bytes, ["-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1"]), "audio/pcm"
    if fmt == "flac":
        return _ffmpeg(wav_bytes, ["-f", "flac"]), "audio/flac"
    if fmt == "mp3":
        return _ffmpeg(wav_bytes, ["-f", "mp3", "-b:a", "128k"]), "audio/mpeg"
    if fmt == "opus":
        return _ffmpeg(wav_bytes, ["-f", "opus", "-b:a", "64k"]), "audio/opus"
    if fmt == "aac":
        return _ffmpeg(wav_bytes, ["-f", "adts", "-b:a", "128k"]), "audio/aac"
    raise HTTPException(status_code=400, detail=f"unsupported format {fmt!r}")


async def _render(text, speaker, fmt, speed, max_audio_ms, temperature, topk) -> tuple[bytes, str]:
    """Serialize GPU access, then run synth+encode off the event loop."""
    async with _gpu_lock:
        def work():
            wav = synthesize(text, speaker, max_audio_ms, temperature, topk)
            return encode_audio(wav, fmt, speed)

        return await asyncio.to_thread(work)


@app.get("/health")
def health():
    return {
        "status": "ok" if "gen" in _state else "loading",
        "model": REPO,
        "device": DEVICE,
        "torch_hip_version": torch.version.hip,
        "cuda_available": torch.cuda.is_available(),
        "sample_rate": SAMPLE_RATE,
        "default_speaker": DEFAULT_SPEAKER,
    }


@app.get("/voices")
def voices():
    return {
        "speakers": "integer speaker ids (model-dependent; 0 and 1 are the known dialogue speakers)",
        "openai_aliases": OPENAI_SPEAKER_MAP,
        "default_speaker": DEFAULT_SPEAKER,
        "sample_rate": SAMPLE_RATE,
    }


class TTSRequest(BaseModel):
    text: str
    speaker: int | None = None
    speed: float = 1.0
    format: str = "wav"
    max_audio_length_ms: float | None = None
    temperature: float = 0.9
    topk: int = 50


@app.post("/tts")
async def tts(req: TTSRequest):
    speaker = req.speaker if req.speaker is not None else DEFAULT_SPEAKER
    max_ms = req.max_audio_length_ms or DEFAULT_MAX_AUDIO_MS
    data, mime = await _render(req.text, speaker, req.format, req.speed, max_ms, req.temperature, req.topk)
    return Response(content=data, media_type=mime)


class SpeechRequest(BaseModel):
    input: str
    model: str | None = None  # accepted and ignored (one model is served)
    voice: str | None = None
    response_format: str = "mp3"
    speed: float = 1.0
    instructions: str | None = None  # accepted and ignored (MisoTTS has no instruct control)


@app.post("/v1/audio/speech")
async def openai_speech(req: SpeechRequest):
    speaker = resolve_speaker(req.voice)
    data, mime = await _render(
        req.input, speaker, req.response_format, req.speed, DEFAULT_MAX_AUDIO_MS, 0.9, 50
    )
    return Response(content=data, media_type=mime)


@app.get("/v1/models")
def list_models():
    return JSONResponse(
        {"object": "list", "data": [{"id": REPO, "object": "model", "owned_by": "miso-labs"}]}
    )
