# Sensory Engine (Sensory Bridge for `llama.cpp`)

> **Disclaimer:** This project was largely written and iterated on with AI assistance. It performs low-level process injection (`LoadLibraryW` on Windows, `ptrace`/`dlopen` or `LD_PRELOAD` on Linux) and runtime function detouring inside `llama-server`. Review the source before running it, use it only on your own local processes, and expect rough edges.

A Windows x64 and Linux (`x86_64`, plus `aarch64` via `LD_PRELOAD`) runtime steering bridge for `llama-server` that injects, blends, and decays GGUF control vectors ("senses") token-by-token directly in the model's residual stream — without touching prompts or restarting the server.

## Overview

The workspace consists of two Rust crates:

- **`sensory_injector`** ([injector/src/main.rs](injector/src/main.rs)) — CLI injector that locates active `llama-server` worker processes (including Router Mode workers with `llama.dll` / `libllama.so` loaded), checks for duplicate loads, and injects the payload via `LoadLibraryW` (Windows), `ptrace` + `dlopen` (Linux `x86_64`), or `--launch` `LD_PRELOAD` (Linux `x86_64` & `aarch64`, zero root).
- **`sensory_payload`** ([payload/src/lib.rs](payload/src/lib.rs)) — Shared library (`sensory_payload.dll` / `libsensory_payload.so`) that hooks `llama_process` (and legacy `llama_decode`) inside `llama.dll` / `libllama.so`, auto-detects model dimensions (`n_embd`, `n_layer`, `n_layer_nextn`), skips auxiliary MTP/draft contexts, and serves an HTTP REST + Server-Sent Events (SSE) API on `127.0.0.1:7777`.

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

- **Windows x64** (MSVC Rust toolchain) or **Linux** (`x86_64` for both runtime `ptrace` attach and `LD_PRELOAD`; `aarch64` via `LD_PRELOAD`)
- Rust toolchain (`cargo`)
- `llama-server` dynamically linked against `llama.dll` / `libllama.so` (built with `-DBUILD_SHARED_LIBS=ON`)

## Building

```bash
# Run unit tests (GGUF parser, ASR envelopes, keep_warm, decode_only, MTP skipping, proprioception, Linux /proc parsers)
cargo test --workspace

# Build release binaries
cargo build --workspace --release
```

Outputs:
- Windows: `target\release\sensory_injector.exe`, `target\release\sensory_payload.dll`
- Linux: `target/release/sensory_injector`, `target/release/libsensory_payload.so`

### CI Builds & Verification

Every push to `main` (and `v*` release tags) automatically builds Windows x64 and Linux x64 release archives via [.github/workflows/build.yml](.github/workflows/build.yml), generates `SHA256SUMS.txt` (for both the archives and inner binaries), and signs GitHub SLSA build provenance attestations:

```bash
# Verify SHA-256 checksums (Linux)
sha256sum -c SHA256SUMS.txt

# Verify SHA-256 checksum (Windows PowerShell)
Get-FileHash -Algorithm SHA256 sensory-bridge-windows-x86_64.zip

# Verify GitHub build provenance attestation
gh attestation verify sensory-bridge-linux-x86_64.tar.gz --repo <owner>/<repo>
```

## Usage

### 1A. Windows — Attach to a Running `llama-server.exe`

Start `llama-server.exe` (single-model or Router Mode) and load your model, then run:

```powershell
# Auto-detect and attach to the active llama-server.exe worker
.\target\release\sensory_injector.exe

# Attach AND auto-load all *.gguf senses in a folder (with recommended il_start/il_end from audit_report.json, sidecar JSONs, or GGUF metadata)
.\target\release\sensory_injector.exe --senses-dir .\sensory_vectors

# Bind HTTP API to all network interfaces (0.0.0.0) instead of localhost-only
.\target\release\sensory_injector.exe --host --senses-dir .\sensory_vectors

# Or bind to a specific interface IP
.\target\release\sensory_injector.exe --host 192.168.1.50

# List all matching router & worker processes without injecting
.\target\release\sensory_injector.exe --list llama-server.exe

# Attach to a specific PID (or custom DLL path) with auto-load
.\target\release\sensory_injector.exe 55320 --senses-dir .\sensory_vectors
.\target\release\sensory_injector.exe 55320 .\target\release\sensory_payload.dll
```

### 1B. Linux — Launch with `LD_PRELOAD` (Recommended, No Root Needed) or Runtime Attach

**Option 1 — Launch via `--launch` (`LD_PRELOAD`, works on `x86_64` and `aarch64`, no `sudo` / `ptrace_scope` needed):**

```bash
# Launch llama-server with libsensory_payload.so preloaded, binding to all interfaces (0.0.0.0)
./target/release/sensory_injector --launch --host --senses-dir ./sensory_vectors -- \
  ./llama-server -m /path/to/model.gguf --port 8080

# Or manually via environment variables:
LD_PRELOAD=/abs/path/to/libsensory_payload.so \
SENSORY_HOST=0.0.0.0 \
SENSORY_SENSES_DIR=/abs/path/to/sensory_vectors \
./llama-server -m /path/to/model.gguf --port 8080
```

**Option 2 — Attach to an already-running `llama-server` (`x86_64` via `ptrace` + `dlopen`):**

```bash
# List running llama-server router & worker PIDs
./target/release/sensory_injector --list llama-server

# Auto-detect and inject into the active llama-server worker (+ auto-load senses, bind all interfaces)
./target/release/sensory_injector --host --senses-dir ./sensory_vectors

# Attach to a specific PID
./target/release/sensory_injector 12345 --senses-dir ./sensory_vectors
```

> **Linux `ptrace` permissions:** Most distros set `kernel.yama.ptrace_scope = 1`, which blocks attaching to non-child processes without elevated privileges. Either use `--launch` (no root required), run the injector with `sudo`, or temporarily allow user-level attach with `sudo sysctl -w kernel.yama.ptrace_scope=0`.

You can also set `SENSORY_SENSES_DIR` in the worker's environment to auto-load a folder immediately on attach, or trigger folder loading at runtime via `POST /load-dir`.

By default the bridge binds to `http://127.0.0.1:7777` (localhost only). Pass `--host` (defaults to `0.0.0.0`), `--host <ip>`, set `SENSORY_HOST=0.0.0.0`, or call `POST /rebind` at runtime to bind to all interfaces or a specific IP. Set `SENSORY_PORT` in the worker's environment to change the base port; if the port is already occupied (e.g., multiple injected Router Mode workers), the payload automatically scans `base..base+16` and logs the bound URL to the worker console.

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
| `POST /rebind` | Rebind the bridge HTTP/SSE listener at runtime (e.g. `{"host":"0.0.0.0"}`) |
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

- **Reloading a rebuilt payload:** Neither Windows (`LoadLibraryW`) nor Linux (`dlopen`) reloads an already-loaded library on a second attach. Restart the `llama-server` worker process before re-injecting a newly compiled `sensory_payload.dll` / `libsensory_payload.so`.
- **Permissions:**
  - **Windows:** If `OpenProcess` fails, run the injector terminal with the same elevation level as `llama-server.exe` (or as Administrator).
  - **Linux:** If `PTRACE_ATTACH` fails with `EPERM`, use `--launch` (zero-root `LD_PRELOAD`), run with `sudo`, or set `sudo sysctl -w kernel.yama.ptrace_scope=0`.
- **Router Mode:** `sensory_injector` prioritizes child worker processes that have `llama.dll` / `libllama.so` loaded and are not yet injected. Use `--list` to inspect all router and worker PIDs. On Linux with `--launch` (`LD_PRELOAD`), child workers inherit `LD_PRELOAD` and automatically bind sequential ports in `7777..7792`.

## License

Licensed under the [MIT License](LICENSE).

