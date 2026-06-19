#!/usr/bin/env bash
# Quick end-to-end check against a running service (default 127.0.0.1:8003).
# Note: MisoTTS is an 8B autoregressive model — each request takes meaningfully
# longer than a small TTS, so these calls are not instant even on a 7900 XTX.
set -euo pipefail
BASE="${1:-http://127.0.0.1:8003}"

echo "== /health =="
curl -fsS "$BASE/health"; echo

echo "== /voices =="
curl -fsS "$BASE/voices" | head -c 400; echo; echo

echo "== /tts (default speaker -> WAV) =="
curl -fsS "$BASE/tts" \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello from Miso on ROCm.","max_audio_length_ms":8000}' \
  -o smoke-default.wav
echo "wrote smoke-default.wav ($(stat -c%s smoke-default.wav) bytes)"

echo "== /tts (speaker 1, faster) =="
curl -fsS "$BASE/tts" \
  -H 'Content-Type: application/json' \
  -d '{"text":"And now, a little quicker.","speaker":1,"speed":1.3,"max_audio_length_ms":8000}' \
  -o smoke-speaker1.wav
echo "wrote smoke-speaker1.wav ($(stat -c%s smoke-speaker1.wav) bytes)"

echo "== /v1/audio/speech (OpenAI voice 'echo' -> MP3) =="
curl -fsS "$BASE/v1/audio/speech" \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","input":"OpenAI-compatible endpoint works.","voice":"echo","response_format":"mp3"}' \
  -o smoke-openai.mp3
echo "wrote smoke-openai.mp3 ($(stat -c%s smoke-openai.mp3) bytes)"

echo "All smoke checks passed."
