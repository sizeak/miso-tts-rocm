# MisoTTS 8B on ROCm

Self-hosted [MisoTTS 8B](https://github.com/MisoLabsAI/MisoTTS) text-to-speech
running on **AMD GPUs via ROCm**, in a container, behind a small HTTP service. It
exposes both a native API and an **OpenAI-compatible** `/v1/audio/speech` endpoint.

MisoTTS is a ~8B-parameter text-to-dialogue RVQ transformer (Sesame CSM-style: a
Llama-8B backbone + a 300M audio decoder over a Mimi 24 kHz codec, with a
SilentCipher watermark). It generates expressive English speech and supports
multi-speaker dialogue and voice cloning from an audio prompt. Modified-MIT
licensed (commercial use allowed; a "Miso Labs" UI credit is required only above
~50M MAU / ~$10M monthly revenue).

> ⚠️ **This is a big model — plan for a 24 GB AMD GPU.** In bf16 the weights are
> ~16 GB and the recommended VRAM is 24 GB, so this realistically targets an
> **RX 7900 XTX (gfx1100, 24 GB)**. It will **not** fit a small integrated GPU
> (e.g. the Radeon 780M), and CPU inference is impractically slow for an 8B
> autoregressive model. Unlike the lighter Kokoro/Qwen images, there is no useful
> CPU fallback here.

## Requirements

- An AMD GPU with **≥ 24 GB VRAM** and ROCm support, `amdgpu` driver loaded
  (`/dev/kfd` + `/dev/dri` present). The RX 7900 XTX (gfx1100) is officially
  supported and needs no `HSA_OVERRIDE_GFX_VERSION`.
- Docker + the Compose plugin. (No host ROCm install needed beyond the driver —
  the container ships its own, matching the model's pinned `torch==2.4.0`.)
- ~30–40 GB disk for the downloaded weights (model + Mimi + SilentCipher + tokenizer).

## Getting started

```bash
# 1. Record your GPU's device-node group IDs into .env (one-time, per host)
echo "RENDER_GID=$(getent group render | cut -d: -f3)"  > .env
echo "VIDEO_GID=$(getent group video | cut -d: -f3)"    >> .env

# 2. Download all weights once (network on, no server yet). ~30–40 GB.
docker compose --profile download run --rm download

# 3. Start the service on http://127.0.0.1:8003
docker compose up --build -d

# 4. Check it's healthy and on the GPU
curl -s http://127.0.0.1:8003/health
```

Quick test (note: an 8B model, so requests aren't instant):

```bash
./smoke-test.sh        # exercises /health, /voices, /tts and the OpenAI endpoint
```

## Speakers (voices)

MisoTTS conditions on an **integer speaker id**, not a named voice preset. Its
dialogue examples use speakers `0` and `1`. Pick one per request:

- Native `/tts`: `"speaker": 0`
- OpenAI `/v1/audio/speech`: pass a bare integer string (`"voice":"1"`) or an
  OpenAI name — `alloy`/`nova`/`shimmer`/`coral`/`sage`/`fable` → speaker `0`,
  `echo`/`onyx`/`ash`/`ballad`/`verse` → speaker `1`.

Set the **default** speaker (used when a request omits one) in `.env`:

```ini
MISO_SPEAKER=1
```

List the mapping live: `curl -s http://127.0.0.1:8003/voices`.

> **Voice cloning** (conditioning on a reference clip via MisoTTS `Segment`
> context) is supported by the underlying model but not yet exposed by this
> HTTP service — see [Out of scope](#out-of-scope).

## Using the API

The service is reachable at `http://127.0.0.1:8003`. Two interfaces are available.

### OpenAI-compatible (drop-in)

`POST /v1/audio/speech` matches OpenAI's TTS API, so existing OpenAI client
code/SDKs work by just pointing the base URL here.

```bash
curl -s http://127.0.0.1:8003/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","input":"Hello there.","voice":"echo","response_format":"mp3"}' \
  -o hello.mp3
```

| Field | Notes |
|-------|-------|
| `input` | text to speak (required) |
| `voice` | speaker integer (`"0"`,`"1"`,…) or an OpenAI name; omitted → `MISO_SPEAKER` |
| `response_format` | `mp3` (default), `opus`, `aac`, `flac`, `wav`, `pcm` |
| `speed` | 0.25–4.0 (default 1.0) — applied as a pitch-preserving post-process (MisoTTS has no native speed control) |
| `model` | accepted and ignored (one model is served) |
| `instructions` | accepted and ignored — MisoTTS has no delivery control |

Python (official OpenAI SDK):

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8003/v1", api_key="not-needed")
client.audio.speech.create(model="tts-1", voice="1", input="Hello from Miso.").stream_to_file("out.mp3")
```

### Native

`POST /tts` returns a WAV by default and exposes the model's sampling knobs:

```bash
curl -s http://127.0.0.1:8003/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello from Miso.","speaker":0,"speed":1.0,"max_audio_length_ms":10000}' \
  -o out.wav
```

| Field | Default | Notes |
|-------|---------|-------|
| `text` | — | text to speak (required) |
| `speaker` | `MISO_SPEAKER` | integer speaker id |
| `format` | `wav` | `wav`,`pcm`,`flac`,`mp3`,`opus`,`aac` |
| `speed` | `1.0` | pitch-preserving post-process |
| `max_audio_length_ms` | `MISO_MAX_AUDIO_MS` (60000) | upper bound; the model stops earlier when done |
| `temperature` | `0.9` | sampling temperature |
| `topk` | `50` | top-k sampling |

Both interfaces run the same model at 24 kHz. **Generation is serialized** — one
request uses the GPU at a time; concurrent calls queue (a 24 GB card can't hold
two 8B generations at once).

## Configuration (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `MISO_SPEAKER` | `0` | default speaker id |
| `MISO_MAX_AUDIO_MS` | `60000` | per-request audio cap (ms) |
| `MISO_TTS_REPO` | `MisoLabs/MisoTTS` | model repo on Hugging Face |
| `MISO_DEVICE` | `cuda` | torch device (ROCm presents as `cuda`) |
| `HF_TOKEN` | _(unset)_ | only if a sub-download is HF-gated |
| `HSA_OVERRIDE_GFX_VERSION` | _(unset)_ | unsupported GPUs only — set via a local override (below); VRAM is usually the real blocker |
| `RENDER_GID` / `VIDEO_GID` | host-specific | GPU device-node access (set in step 1) |

### Unsupported GPUs

gfx1100 (RX 7900 XTX) is officially supported and needs nothing extra. For an
unsupported arch you would add an `HSA_OVERRIDE_GFX_VERSION` via a gitignored
`docker-compose.override.yml` (Compose merges it automatically):

```yaml
services:
  miso-tts: { environment: { HSA_OVERRIDE_GFX_VERSION: "11.0.0" } }
  download: { environment: { HSA_OVERRIDE_GFX_VERSION: "11.0.0" } }
```

…but on a small iGPU the **~16 GB VRAM requirement**, not the arch, is what stops
it. This image has no CPU fallback worth using.

## Notes & troubleshooting

- **`Permission denied` on `/dev/kfd`** — `RENDER_GID`/`VIDEO_GID` in `.env` don't
  match your host; regenerate them (step 1).
- **Out-of-memory at load / first request** — the card has < 24 GB free. Close
  other GPU consumers; this model needs a dedicated 24 GB card.
- **First request is slow** — MIOpen compiles kernels on first use (cached to the
  `/tmp` tmpfs) and the model is autoregressive; subsequent requests are faster.
- **`torch is not a ROCm build`** — only happens if the base image or a dependency
  swapped in a CUDA torch; the Dockerfile pins `torch`/`torchaudio` to the ROCm
  2.4.0 build via a constraints file to prevent exactly that.
- **Security** — binds to `127.0.0.1` only, runs as a non-root user with a
  read-only root filesystem and all Linux capabilities dropped. GPU passthrough
  (`/dev/kfd`) is not a hardware sandbox, but weights are fetched in a separate
  step so the serving container needs no internet access in steady state.

## Out of scope

- **Voice cloning / multi-turn dialogue context** — MisoTTS accepts prior
  `Segment`s (reference audio + transcript) to clone a voice and carry dialogue
  prosody. This service currently sends an empty context (`context=[]`); exposing
  a cloning endpoint (upload a prompt clip + transcript) is a natural extension.
- **Quantized (int8/4-bit) inference** — the image runs bf16 and omits
  `bitsandbytes` (its CUDA build has no ROCm place; `moshi_compat` keeps the bf16
  path off it). Quantization would need a ROCm bitsandbytes and is untested.
- **torch.compile / Triton** — disabled (`NO_TORCH_COMPILE=1`) as it's unreliable
  on ROCm and unnecessary for inference.
