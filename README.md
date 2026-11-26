# Sensory Engine (Sensory Bridge for `llama.cpp`)

> **Disclaimer:** This project was largely written and iterated on with AI assistance. It performs low-level Windows process injection (`LoadLibraryW`) and runtime function detouring inside `llama-server.exe`. Review the source before running it, use it only on your own local processes, and expect rough edges.

A Windows x64 runtime steering bridge for `llama-server.exe` that injects, blends, and decays GGUF control vectors ("senses") token-by-token directly in the model's residual stream — without touching prompts or restarting the server.

## Overview

The workspace consists of two Rust crates:

- **`sensory_injector`** ([injector/src/main.rs](injector/src/main.rs)) — CLI injector that locates active `llama-server.exe` worker processes (including Router Mode workers with `llama.dll` loaded), checks for duplicate loads, and injects `sensory_payload.dll` via `LoadLibraryW`.
- **`sensory_payload`** ([payload/src/lib.rs](payload/src/lib.rs)) — Injected DLL that hooks `llama_process` (and legacy `llama_decode`) inside `llama.dll`, auto-detects model dimensions (`n_embd`, `n_layer`, `n_layer_nextn`), skips auxiliary MTP/draft contexts, and serves an HTTP REST + Server-Sent Events (SSE) API on `127.0.0.1:7777`.

### Features

- **Direct C-API hooking**: Hooks exported `llama_process` (`LLAMA_PROCESS_TYPE_DECODE`) and `llama_decode` with a thread-local re-entrancy guard (no fragile x86 disassembly or C++ name mangling).
- **Multi-sense blending & Attack–Sustain–Release (ASR) envelopes**: Queue overlapping pulses with `onset`, `attack`, `sustain`, `tokens`, `decay`, per-pulse layer bounds, and optional negative strength to suppress a direction.
- **Sustained ambient steering**: Hold constant background senses via `/ambient` with zero per-token upload overhead once applied.
- **GGUF control vector loader**: Parses GGUF v2/v3 `direction.<layer>` tensors (`F32`, `F16`, `BF16`) with `general.alignment` support; missing layers remain `0.0`.
- **Safe multi-context handling**: Automatically skips mismatched draft models and `n_layer <= 1` MTP draft contexts (e.g., `gemma4_assistant`) without corrupting them or consuming impulse ticks.
- **CUDA-safe synchronization**: Calls `llama_synchronize(ctx)` before mutating cvec buffers to avoid async stream races.
- **Optional native `llama.cpp` extensions** *(auto-detected at attach time; gracefully degrades on stock `llama.dll`)*:
  - **Steering modes** (`llama_set_adapter_cvec_mode`): `add`, `norm_preserving` (spherical on-manifold rotation), and `clamped` (homeostatic ceiling).
  - **Zero-stall `keep_warm`**: Uploads zero buffers over the warm layer band when idle so CUDA graphs stay intact between pulses (requires in-place cvec updates in `llama.cpp`).
  - **Decode-only & per-`seq_id` gating** (`llama_batch_ext_n_tokens`, `llama_batch_ext_get_seq_id`): Skips multi-token prompt prefill batches and allows targeting a single server slot.
  - **Live bidirectional proprioception** (`llama_set_eval_callback` + `ggml_backend_tensor_get`): Reads `l_out-{probe_layer}` per token, streams live projections/cosines over SSE (`/telemetry/stream`), and supports closed-loop `target_cos` auto-tapering.

## Requirements

- Windows x64
- Rust toolchain (MSVC target)
- `llama-server.exe` dynamically linked against `llama.dll` (tested with `BUILD_SHARED_LIBS=ON`)

## Building

```powershell
# Run unit tests (GGUF parser, ASR envelopes, keep_warm, decode_only, MTP skipping, proprioception)
cargo test --workspace

# Build release binaries
cargo build --workspace --release
```

Outputs:
- `target\release\sensory_injector.exe`
- `target\release\sensory_payload.dll`

## Usage

### 1. Attach to a Running `llama-server.exe`

Start `llama-server.exe` (single-model or Router Mode) and load your model, then run:

```powershell
# Auto-detect and attach to the active llama-server.exe worker
.\target\release\sensory_injector.exe

# Attach AND auto-load all *.gguf senses in a folder (with recommended il_start/il_end from audit_report.json, sidecar JSONs, or GGUF metadata)
.\target\release\sensory_injector.exe --senses-dir .\sensory_vectors

# List all matching router & worker processes without injecting
.\target\release\sensory_injector.exe --list llama-server.exe

# Attach to a specific PID (or custom DLL path) with auto-load
.\target\release\sensory_injector.exe 55320 --senses-dir .\sensory_vectors
.\target\release\sensory_injector.exe 55320 .\target\release\sensory_payload.dll
```

You can also set `SENSORY_SENSES_DIR` in the worker's environment to auto-load a folder immediately on attach, or trigger folder loading at runtime via `POST /load-dir`.

By default the bridge binds to `http://127.0.0.1:7777`. Set `SENSORY_PORT` in the worker's environment to change the base port; if the port is already occupied (e.g., multiple injected Router Mode workers), the payload automatically scans `base..base+16` and logs the bound URL to the worker console.

### 2. Load a Control Vector & Trigger a Pulse

```bash
# Check status and auto-detected model / capabilities
curl http://127.0.0.1:7777/status

# Load a GGUF control vector
curl -X POST http://127.0.0.1:7777/load \
  -H "Content-Type: application/json" \
  -d '{
    "name": "warm_touch",
    "gguf_path": "C:\\path\\to\\sense_warm_touch.gguf",
    "il_start": 16,
    "il_end": 24
  }'

# Queue a live ASR pulse
curl -X POST http://127.0.0.1:7777/pulse \
  -H "Content-Type: application/json" \
  -d '{
    "sense": "warm_touch",
    "onset": 0,
    "attack": 2,
    "sustain": 6,
    "strength": 2.0,
    "tokens": 24,
    "decay": 0.90
  }'
```

---

## HTTP API Reference

All endpoints accept and return JSON (`Content-Type: application/json`) with CORS enabled (`Access-Control-Allow-Origin: *`).

| Method & Path | Description |
| --- | --- |
| `GET /status` | Hook addresses, detected model/contexts, capabilities, config, loaded senses, ambient levels, and active impulses |
| `POST /load` | Load a `.gguf` control vector as a named sense |
| `POST /load-dir` | Auto-load all `.gguf` control vectors in a folder with recommended `il_start`/`il_end` from JSON/GGUF metadata |
| `POST /unload` | Unload a sense and clear any impulses/ambient entries referencing it |
| `POST /pulse` | Queue a live ASR sensory impulse |
| `POST /ambient` | Set (or clear with `0.0`) a continuous background sense |
| `POST /config` | Update global layer bounds, steering mode, gating, keep-warm, or upload throttle |
| `POST /clear` | Clear active impulses (and ambient senses unless `impulses_only: true`) |
| `POST /telemetry` | Enable/disable live `l_out` proprioception callback and set `probe_layer` |
| `GET /telemetry` | Read latest proprioception sample and rolling 128-token history |
| `GET /telemetry/stream` | Live Server-Sent Events (`text/event-stream`) feed of per-token readings |

### Request Payloads

#### `POST /load`
```json
{
  "name": "warm_touch",
  "gguf_path": "C:\\path\\to\\sense_warm_touch.gguf",
  "il_start": 16,
  "il_end": 24
}
```
- `il_start` / `il_end` are optional; if set, they store that sense's recommended layer range (clamped to `1..=(n_layer - 1)` at runtime).

#### `POST /load-dir`
```json
{
  "dir": "C:\\path\\to\\sensory_vectors"
}
```
- Loads all `*.gguf` files in `dir` (automatically skipping `thought_axis*.gguf` cache files).
- Resolves each sense's per-sense recommended `il_start..=il_end` in priority order: per-sense `.json` sidecars (in `dir` or `dir/senses/`) > `audit_report.json` > embedded `sensory.recommended_il_start`/`sensory.recommended_il_end` GGUF metadata > tensor layer range.

#### `POST /unload`
```json
{
  "name": "warm_touch"
}
```

#### `POST /pulse`
```json
{
  "sense": "warm_touch",
  "onset": 0,
  "attack": 2,
  "sustain": 6,
  "strength": 2.0,
  "tokens": 24,
  "decay": 0.90,
  "il_start": 16,
  "il_end": 24,
  "min_strength": 0.05,
  "seq_id": 0,
  "target_cos": 0.25
}
```
- Only `sense` is required. Defaults: `onset=0`, `attack=0`, `sustain=0`, `strength=2.0`, `tokens=24`, `decay=0.90`, `min_strength=0.05`.
- `seq_id` (optional): restrict this pulse to a specific `llama-server` sequence/slot ID.
- `target_cos` (optional): when telemetry is active, exit attack/sustain into release as soon as the live cosine similarity for `sense` reaches `target_cos`.

#### `POST /ambient`
```json
{
  "sense": "warm_touch",
  "strength": 0.5
}
```
- Set `strength` to `0.0` to remove the ambient sense.

#### `POST /config`
```json
{
  "il_start": 16,
  "il_end": 24,
  "mode": "norm_preserving",
  "decode_only": true,
  "keep_warm": true,
  "update_interval": 1
}
```
- All fields are optional.
- `il_start` / `il_end`: pass `<= 0` to clear the global override and fall back to each sense's layer range.
- `mode`: `"add"`, `"norm_preserving"` *(default)*, or `"clamped"`.
- `decode_only`: default `true` (skip prompt prefill batches where `n_tokens > 1`).
- `keep_warm`: default `true` (upload zeros on the active band instead of detaching cvec between pulses).
- `update_interval`: default `1` (upload every N steps during decay; useful on stock `llama.dll` to reduce `sched_reserve()` stalls).

#### `POST /clear`
```json
{
  "impulses_only": false,
  "hard": false
}
```
- Body is optional. Set `hard: true` to pass `NULL` to `llama_set_adapter_cvec` on the next decode step (detaches cvec graph nodes even when `keep_warm` is enabled).

#### `POST /telemetry` & `GET /telemetry/stream`
```json
{
  "enabled": true,
  "probe_layer": 20
}
```
- Omit `probe_layer` (or pass `0`) to probe the midpoint of `[il_start, il_end]`.
- Connecting to `GET /telemetry/stream` automatically enables telemetry and emits one SSE event per generated token:
  ```text
  data: {"step":99,"ctx_ptr":"0x1a2b...","layer":20,"residual_norm":64.18,"projections":{"warm_touch":9.31},"cosines":{"warm_touch":0.145}}
  ```

---

## Stock `llama.dll` vs Extended `llama.dll`

`sensory_payload.dll` checks available exports on startup and reports them under `capabilities` in `GET /status`:

| Capability | Export Required | Behavior on Stock `llama.dll` |
| --- | --- | --- |
| Live cvec injection & ASR blending | `llama_process` / `llama_decode`, `llama_set_adapter_cvec` | Supported (use `update_interval > 1` if per-token `sched_reserve()` slows decay) |
| Norm-preserving & clamped modes | `llama_set_adapter_cvec_mode` | Falls back to standard additive `ggml_add` |
| Decode-only & per-`seq_id` gating | `llama_batch_ext_n_tokens`, `llama_batch_ext_get_seq_id` | Treats `llama_process` batches as single-token (`n_tokens = 1`) |
| Live proprioception & SSE telemetry | `llama_set_eval_callback`, `ggml_backend_tensor_get` | Telemetry callback stays inactive |

## Notes & Troubleshooting

- **Reloading a rebuilt DLL:** Windows does not reload an already-loaded DLL on a second `LoadLibraryW` call. Restart the `llama-server.exe` worker process before re-injecting a newly compiled `sensory_payload.dll`.
- **Permissions:** If `OpenProcess` fails, run the injector terminal with the same elevation level as `llama-server.exe` (or as Administrator).
- **Router Mode:** `sensory_injector.exe` prioritizes child worker processes that have `llama.dll` loaded and are not yet injected. Use `--list` to inspect all router and worker PIDs.

## License

Licensed under the [MIT License](LICENSE).

