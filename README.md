# Ravisha — Mental Health Support Companion

A serene, **100% client-side, privacy-first real-time voice companion** hosted on **GitHub Pages**.

Ravisha replaces server-bound Python audio pipelines with a **state-of-the-art local browser voice stack** — **zero Whisper**, **zero audio uploads**, and **Bring-Your-Own-Key (BYOK)** streaming AI brains.

---

## Architecture

```mermaid
flowchart LR
    Mic["Microphone\n(16 kHz AudioWorklet\n40 ms chunks + VAD)"] --> TinyASR["Telegram TinyASR\n(Rust/WASM SIMD + Silero VAD)\nWeb Worker"]
    TinyASR -->|"Live Partial Transcript\n& Final Text"| Crisis["Crisis Safety\nGuardrail\n(Multi-language)"]
    Crisis --> LLM["Streaming BYOK Brain\n(Gemini / Groq / OpenAI\n/ OpenRouter)"]
    LLM -->|"SSE Token Stream"| Chunker["SentenceChunker\n(Early First-Clause Flush)"]
    Chunker -->|"Clauses"| Kokoro["Kokoro-82M Neural TTS\n(WebGPU fp32 / WASM q8)\nDedicated Web Worker"]
    Kokoro -->|"24 kHz PCM\n(Zero-Copy Transfer)"| Player["Gapless Web Audio\nQueue Player + Analyser"]
    Player --> Orb["60 fps Breathing\nVoice Orb"]
    Mic -->|"Barge-In Trigger"| Player
```

---

## What Makes This Pipeline SOTA

- **Telegram TinyASR (NO Whisper)** — Runs `dkaraush/tinyasr` (Apache-2.0) pre-compiled Rust/WebAssembly (`tinyasr-relaxed.wasm` with automatic `tinyasr.wasm` fallback) + built-in **Silero VAD** and INT4 Zapformer/Zipformer packs from `TelegramMessenger/TinyASR` (~31–37 MB gzipped, cached locally in the browser Cache API). Supports live word-by-word partial transcripts as you speak!
- **Human-Like Neural Voice (Kokoro-82M)** — Runs `kokoro-js` (`onnx-community/Kokoro-82M-v1.0-ONNX`) in a dedicated ES module Web Worker with **WebGPU (`fp32`) acceleration** and automatic **WASM (`q8`) fallback** for static hosts like GitHub Pages. Includes curated calm voices (`af_heart` default, `af_nicole`, `af_bella`, `af_sky`, `bf_emma`, `am_michael`, `bm_george`) and speaking speed control.
- **Natural Voice Turn-Taking & Barge-In** — Adaptive noise-floor VAD with 360 ms pre-speech ring buffer, configurable therapeutic pause tolerance, Push-to-Talk mode, and gentle **Barge-In interruption** (speak anytime to fade out Ravisha and abort pending LLM/TTS work immediately).
- **Ultra-Low Time-To-First-Audio (TTFA)** — True SSE streaming directly from your browser to **Google Gemini**, **Groq**, **OpenAI**, or **OpenRouter/Custom** feeds a streaming `SentenceChunker` with early first-clause flushing straight into Kokoro-82M and a gapless Web Audio `AudioQueuePlayer`.
- **Mental Health First UX** — Evening/Morning Sanctuary themes, 60 fps audio-reactive Breathing Orb, Mood Check-in pills, interactive **4-7-8 / Box Breathing** pacer, **5-4-3-2-1 Sensory Grounding** checklist, multi-language Crisis Safety Banner & verified helplines (India Tele-MANAS `14416`, iCall `9152987821`, Vandrevala `9999666555`, US/CA `988`, UK `116 123`), local-only chat history, and live **Pipeline Telemetry** (`Finalize ms`, `LLM TTFT`, `TTS TTFA`, `Total → Voice`).
- **Multilingual Ready** — Supports English, Hindi (Devanagari & Hinglish), Bengali, Marathi, Tamil, Telugu, Kannada, Malayalam, Gujarati, Punjabi, Spanish, French, German, Italian, and Portuguese via TinyASR packs. Non-English scripts automatically use the browser's local speech synthesis voice alongside Kokoro-82M's native English voices.

---

## Privacy & BYOK Key Security

- **Voice stays local**: Your microphone audio is processed strictly on-device by Telegram TinyASR in WebAssembly.
- **No backend server**: Ravisha is a static site served from GitHub Pages.
- **BYOK only**: Your AI API key is stored strictly in your browser (`localStorage` or `sessionStorage`, your choice) and sent directly to the provider you select. **Never commit API keys to git.**

---

## Local Development

```bash
npm install
npm run dev
```

Available scripts:

```bash
npm run lint       # ESLint check
npm run typecheck  # TypeScript strict check
npm run test       # Vitest unit tests
npm run build      # Production build to dist/
npm run preview    # Preview production build locally
```

---

## Deploy to GitHub Pages (CI/CD)

CI/CD workflows are included under `.github/workflows/`:

- `ci.yml` — Runs lint, typecheck, unit tests, and build on every push/PR to `main`.
- `deploy.yml` — Builds with the exact GitHub Pages subpath (`VITE_BASE_PATH=/<repo-name>/`), adds `404.html` SPA fallback, and deploys automatically to GitHub Pages.

### 2-Step Activation

1. Push this repository to `main` on GitHub.
2. In your GitHub repo, open **Settings → Pages → Build and deployment → Source** and select **GitHub Actions**.

Subsequent pushes to `main` will automatically test, build, and publish your live site!

---

## Open-Source Attributions

- **Telegram TinyASR** — [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) & [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) (Apache-2.0 License, see [`public/tinyasr/LICENSE-APACHE.txt`](public/tinyasr/LICENSE-APACHE.txt)).
- **Kokoro-82M TTS** — [`kokoro-js`](https://www.npmjs.com/package/kokoro-js) / `onnx-community/Kokoro-82M-v1.0-ONNX` (Apache-2.0).

---

## Disclaimer

Ravisha is an AI-powered emotional support companion and is **not** a substitute for licensed therapy, medical advice, diagnosis, or emergency services. If you are in crisis, please reach out to a trusted person, local emergency services, or one of the 24/7 helplines listed inside the app (**14416** in India, **988** in US/Canada, **116 123** in UK, or [findahelpline.com](https://findahelpline.com/)).
