/// <reference lib="webworker" />

import { SILERO_VAD_URL, TINYASR_CACHE_NAME } from '../config/catalog';
import type { TinyAsrEvent } from '../types';

interface TinyAsrWasmExports {
  memory: WebAssembly.Memory;
  tinyasr_alloc: (n: number) => number;
  tinyasr_dealloc: (ptr: number, n: number) => void;
  tinyasr_clock: () => number;
  tinyasr_load: (
    modelPtr: number,
    modelLen: number,
    vadPtr: number,
    vadLen: number,
    errPtr: number,
    errLen: number,
  ) => number;
  tinyasr_session_new: (
    model: number,
    langPtr: number,
    clockFn: number,
    beam: number,
    reserved: number,
    errPtr: number,
    errLen: number,
  ) => number;
  tinyasr_session_push: (session: number, pcmPtr: number, len: number) => number;
  tinyasr_session_finish: (session: number) => number;
  tinyasr_session_free: (session: number) => void;
}

type WorkerCommand =
  | { type: 'init'; baseUrl: string }
  | { type: 'loadModel'; file: string; url: string; mb: number }
  | { type: 'startSession'; file: string; lang: string }
  | { type: 'pushAudio'; pcm: Float32Array }
  | { type: 'finishSession'; requestId: string }
  | { type: 'abortSession' };

const ctx = self as unknown as DedicatedWorkerGlobalScope;
const encoder = new TextEncoder();
const decoder = new TextDecoder();

let exportsApi: TinyAsrWasmExports | null = null;
let vadBytes: Uint8Array | null = null;
let currentSession = 0;
let currentModelPtr = 0;
const loadedModels = new Map<string, number>();

// Beam width 1 (greedy) gives ultra-low latency streaming inside WebAssembly.
const BEAM_WIDTH = 1;

function memBytes(): Uint8Array {
  return new Uint8Array(exportsApi!.memory.buffer);
}

function readCStr(ptr: number): string {
  if (!ptr || !exportsApi) return '';
  const bytes = memBytes();
  let end = ptr;
  while (end < bytes.length && bytes[end] !== 0) end++;
  return decoder.decode(bytes.subarray(ptr, end));
}

function allocCopy(data: Uint8Array): [number, number] {
  const ptr = exportsApi!.tinyasr_alloc(data.length);
  memBytes().set(data, ptr);
  return [ptr, data.length];
}

function allocCStr(value: string): [number, number] {
  return allocCopy(encoder.encode(`${value}\0`));
}

function freeAlloc([ptr, len]: [number, number]): void {
  exportsApi!.tinyasr_dealloc(ptr, len);
}

function withPcm<T>(pcm: Float32Array, fn: (ptr: number) => T): T {
  const byteLen = pcm.length * 4;
  const ptr = exportsApi!.tinyasr_alloc(byteLen);
  new Float32Array(exportsApi!.memory.buffer, ptr, pcm.length).set(pcm);
  try {
    return fn(ptr);
  } finally {
    exportsApi!.tinyasr_dealloc(ptr, byteLen);
  }
}

async function gunzipIfNeeded(buffer: ArrayBuffer): Promise<ArrayBuffer> {
  const header = new Uint8Array(buffer, 0, Math.min(2, buffer.byteLength));
  if (header[0] !== 0x1f || header[1] !== 0x8b) {
    return buffer;
  }
  const stream = new Blob([buffer])
    .stream()
    .pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

async function openCache(): Promise<Cache | null> {
  try {
    if (typeof caches !== 'undefined') {
      return await caches.open(TINYASR_CACHE_NAME);
    }
  } catch {
    // Private browsing or disabled Cache API — continue without persistence.
  }
  return null;
}

async function fetchCachedBinary(
  url: string,
  expectedMb: number,
  onProgress?: (
    progress: number,
    receivedMb: number,
    totalMb: number,
    fromCache: boolean,
  ) => void,
): Promise<{ buffer: ArrayBuffer; cached: boolean }> {
  const cache = await openCache();
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onProgress?.(100, buf.byteLength / 1e6, buf.byteLength / 1e6, true);
      return { buffer: buf, cached: true };
    }
  }

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Download failed (${response.status}): ${url}`);
  }

  const contentLength = Number(response.headers.get('content-length') || 0);
  const totalBytes = contentLength > 0 ? contentLength : expectedMb * 1e6;

  let rawBuffer: ArrayBuffer;
  if (response.body && onProgress) {
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      const pct = Math.min(99, Math.round((received / totalBytes) * 100));
      onProgress(pct, received / 1e6, totalBytes / 1e6, false);
    }
    rawBuffer = await new Blob(chunks as BlobPart[]).arrayBuffer();
  } else {
    rawBuffer = await response.arrayBuffer();
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(rawBuffer.slice(0), {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      );
    } catch {
      // Cache quota exceeded — safe to continue in memory.
    }
  }

  onProgress?.(100, rawBuffer.byteLength / 1e6, rawBuffer.byteLength / 1e6, false);
  return { buffer: rawBuffer, cached: false };
}

async function pickWasmBinary(
  baseUrl: string,
): Promise<{ bytes: ArrayBuffer; simd: 'relaxed' | 'standard' }> {
  const normalizedBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const relaxedUrl = `${normalizedBase}tinyasr/tinyasr-relaxed.wasm`;
  const standardUrl = `${normalizedBase}tinyasr/tinyasr.wasm`;

  try {
    const res = await fetch(relaxedUrl);
    if (res.ok) {
      const buf = await res.arrayBuffer();
      if (WebAssembly.validate(buf)) {
        return { bytes: buf, simd: 'relaxed' };
      }
    }
  } catch {
    // Fall back to standard SIMD128 build.
  }

  const res = await fetch(standardUrl);
  if (!res.ok) {
    throw new Error(`Failed to fetch TinyASR WASM binary (${res.status})`);
  }
  return { bytes: await res.arrayBuffer(), simd: 'standard' };
}

function parseEvents(ptr: number): TinyAsrEvent[] {
  const json = readCStr(ptr);
  if (!json) return [];
  try {
    const parsed = JSON.parse(json) as TinyAsrEvent[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function freeActiveSession(): void {
  if (currentSession && exportsApi) {
    exportsApi.tinyasr_session_free(currentSession);
    currentSession = 0;
  }
}

ctx.onmessage = async (event: MessageEvent<WorkerCommand>) => {
  const msg = event.data;

  try {
    if (msg.type === 'init') {
      ctx.postMessage({
        type: 'progress',
        stage: 'downloading',
        progress: 12,
        label: 'Loading TinyASR WASM runtime...',
      });

      const [{ bytes: wasmBytes, simd }, vadDownload] = await Promise.all([
        pickWasmBinary(msg.baseUrl),
        fetchCachedBinary(SILERO_VAD_URL, 1.9, (pct) => {
          ctx.postMessage({
            type: 'progress',
            stage: 'downloading',
            progress: 15 + Math.round(pct * 0.7),
            label: 'Loading Silero VAD...',
          });
        }),
      ]);

      const vadUnpacked = await gunzipIfNeeded(vadDownload.buffer);
      vadBytes = new Uint8Array(vadUnpacked);

      const module = await WebAssembly.compile(wasmBytes);
      const instance = await WebAssembly.instantiate(module, {
        env: { now: () => performance.now() / 1000 },
      });

      exportsApi = instance.exports as unknown as TinyAsrWasmExports;

      ctx.postMessage({
        type: 'ready',
        simd,
        engine:
          simd === 'relaxed'
            ? 'TinyASR WASM (Relaxed SIMD)'
            : 'TinyASR WASM (SIMD)',
      });
      return;
    }

    if (!exportsApi || !vadBytes) {
      throw new Error('TinyASR worker is not initialized yet.');
    }

    if (msg.type === 'loadModel') {
      if (loadedModels.has(msg.file)) {
        currentModelPtr = loadedModels.get(msg.file)!;
        ctx.postMessage({
          type: 'modelLoaded',
          file: msg.file,
          loadMs: 0,
          cached: true,
        });
        return;
      }

      const start = performance.now();
      const { buffer, cached } = await fetchCachedBinary(
        msg.url,
        msg.mb,
        (pct, receivedMb, totalMb, fromCache) => {
          ctx.postMessage({
            type: 'progress',
            stage: 'downloading',
            progress: pct,
            label: fromCache
              ? `Loading cached ${msg.file}...`
              : `Downloading ${msg.file} (${receivedMb.toFixed(1)} / ${totalMb.toFixed(1)} MB)`,
            cached: fromCache,
          });
        },
      );

      ctx.postMessage({
        type: 'progress',
        stage: 'loading',
        progress: 98,
        label: `Unpacking ${msg.file}...`,
        cached,
      });

      const unpacked = await gunzipIfNeeded(buffer);
      const modelAlloc = allocCopy(new Uint8Array(unpacked));
      const vadAlloc = allocCopy(vadBytes);
      const errPtr = exportsApi.tinyasr_alloc(256);
      memBytes()[errPtr] = 0;

      const modelHandle = exportsApi.tinyasr_load(
        modelAlloc[0],
        modelAlloc[1],
        vadAlloc[0],
        vadAlloc[1],
        errPtr,
        256,
      );

      freeAlloc(modelAlloc);
      freeAlloc(vadAlloc);
      const errMsg = readCStr(errPtr);
      exportsApi.tinyasr_dealloc(errPtr, 256);

      if (!modelHandle) {
        throw new Error(errMsg || `Failed to load TinyASR pack: ${msg.file}`);
      }

      loadedModels.set(msg.file, modelHandle);
      currentModelPtr = modelHandle;

      ctx.postMessage({
        type: 'modelLoaded',
        file: msg.file,
        loadMs: Math.round(performance.now() - start),
        cached,
      });
      return;
    }

    if (msg.type === 'startSession') {
      freeActiveSession();
      const modelPtr = loadedModels.get(msg.file) ?? currentModelPtr;
      if (!modelPtr) {
        throw new Error(`TinyASR model pack not loaded: ${msg.file}`);
      }
      currentModelPtr = modelPtr;

      const langAlloc = allocCStr(msg.lang);
      const errPtr = exportsApi.tinyasr_alloc(512);
      memBytes()[errPtr] = 0;

      const session = exportsApi.tinyasr_session_new(
        modelPtr,
        langAlloc[0],
        exportsApi.tinyasr_clock(),
        BEAM_WIDTH,
        0,
        errPtr,
        512,
      );

      freeAlloc(langAlloc);
      const errMsg = readCStr(errPtr);
      exportsApi.tinyasr_dealloc(errPtr, 512);

      if (!session) {
        throw new Error(errMsg || `Could not start TinyASR session for "${msg.lang}".`);
      }

      currentSession = session;
      return;
    }

    if (msg.type === 'pushAudio') {
      if (!currentSession || msg.pcm.length === 0) return;
      const eventsPtr = withPcm(msg.pcm, (ptr) =>
        exportsApi!.tinyasr_session_push(currentSession, ptr, msg.pcm.length),
      );
      const events = parseEvents(eventsPtr);
      if (events.length > 0) {
        ctx.postMessage({ type: 'events', events });
      }
      return;
    }

    if (msg.type === 'finishSession') {
      const start = performance.now();
      let events: TinyAsrEvent[] = [];
      if (currentSession) {
        const eventsPtr = exportsApi.tinyasr_session_finish(currentSession);
        events = parseEvents(eventsPtr);
        freeActiveSession();
      }
      ctx.postMessage({
        type: 'finished',
        requestId: msg.requestId,
        events,
        latencyMs: Math.round(performance.now() - start),
      });
      return;
    }

    if (msg.type === 'abortSession') {
      freeActiveSession();
      return;
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    ctx.postMessage({ type: 'error', message });
  }
};
