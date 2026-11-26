pub mod engine;
pub mod ffi;
pub mod gguf;

use engine::{default_min_strength, BatchMeta, CvecMode, Impulse, SensoryState, StepAction};
use ffi::{
    FnLlamaDecode, FnLlamaProcess, GgmlTensor, LlamaApi, LlamaBatch, GGML_TYPE_F32,
    LLAMA_PROCESS_TYPE_DECODE,
};
use once_cell::sync::Lazy;
use retour::RawDetour;
use serde::Deserialize;
use std::cell::Cell;
use std::ffi::{c_void, CStr};
use std::io::Read;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex, OnceLock};
use tiny_http::{Header, Method, Response, Server, StatusCode};
use windows_sys::core::BOOL;
use windows_sys::Win32::Foundation::{CloseHandle, HINSTANCE};
use windows_sys::Win32::System::Console::{AllocConsole, GetConsoleWindow};
use windows_sys::Win32::System::LibraryLoader::DisableThreadLibraryCalls;
use windows_sys::Win32::System::SystemServices::{DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH};
use windows_sys::Win32::System::Threading::CreateThread;

static STATE: Lazy<Mutex<SensoryState>> = Lazy::new(|| Mutex::new(SensoryState::new()));
static API: OnceLock<LlamaApi> = OnceLock::new();
static ORIG_PROCESS: OnceLock<FnLlamaProcess> = OnceLock::new();
static ORIG_DECODE: OnceLock<FnLlamaDecode> = OnceLock::new();
static DETOURS: Lazy<Mutex<Vec<RawDetour>>> = Lazy::new(|| Mutex::new(Vec::new()));
static SSE_CLIENTS: Lazy<Mutex<Vec<mpsc::SyncSender<String>>>> =
    Lazy::new(|| Mutex::new(Vec::new()));

// Fast lock-free probe config read inside ggml_backend_sched_eval_callback
static PROBE_LAYER: AtomicI32 = AtomicI32::new(-1);
static ACTIVE_CTX_PTR: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static IN_DECODE_HOOK: Cell<bool> = const { Cell::new(false) };
}

fn broadcast_sse(json_payload: &str) {
    if let Ok(mut clients) = SSE_CLIENTS.lock() {
        let msg = format!("data: {}\n\n", json_payload);
        clients.retain(|tx| match tx.try_send(msg.clone()) {
            Ok(()) => true,
            Err(mpsc::TrySendError::Full(_)) => true, // slow client, keep alive
            Err(mpsc::TrySendError::Disconnected(_)) => false,
        });
    }
}

/// Live proprioception callback attached via `llama_set_eval_callback` ONLY when telemetry is enabled.
unsafe extern "C" fn proprioception_eval_cb(
    t_ptr: *mut GgmlTensor,
    ask: bool,
    _user_data: *mut c_void,
) -> bool {
    if t_ptr.is_null() {
        return false;
    }
    let target_layer = PROBE_LAYER.load(Ordering::Relaxed);
    if target_layer < 1 {
        return false;
    }

    let t = &*t_ptr;
    let name = CStr::from_ptr(t.name.as_ptr()).to_bytes();
    if !name.starts_with(b"l_out-") {
        return false;
    }

    let Ok(layer_str) = std::str::from_utf8(&name[6..]) else {
        return false;
    };
    let Ok(il) = layer_str.parse::<i32>() else {
        return false;
    };
    if il != target_layer {
        return false;
    }

    if ask {
        return true;
    }

    if t.ttype != GGML_TYPE_F32 || t.data.is_null() || t.ne[0] <= 0 || t.ne[1] <= 0 {
        return true;
    }

    let n_embd = t.ne[0] as usize;
    let n_tokens = t.ne[1] as usize;
    let row_bytes = n_embd * std::mem::size_of::<f32>();
    let stride = if t.nb[1] >= row_bytes { t.nb[1] } else { row_bytes };
    // Read the latest token row (last row of ubatch)
    let offset = (n_tokens - 1) * stride;

    let mut hidden = vec![0.0f32; n_embd];
    if let Some(api) = API.get() {
        if let Some(get_fn) = api.tensor_get {
            get_fn(
                t_ptr as *const GgmlTensor,
                hidden.as_mut_ptr() as *mut c_void,
                offset,
                row_bytes,
            );
        } else {
            let src = (t.data as *const u8).add(offset);
            std::ptr::copy_nonoverlapping(src, hidden.as_mut_ptr() as *mut u8, row_bytes);
        }
    }

    let ctx_ptr = ACTIVE_CTX_PTR.load(Ordering::Relaxed);
    let sample_opt = STATE
        .lock()
        .ok()
        .map(|mut st| st.record_probe_hidden(ctx_ptr, il, &hidden));

    if let Some(sample) = sample_opt {
        if let Ok(line) = serde_json::to_string(&sample) {
            broadcast_sse(&line);
        }
    }

    true
}

unsafe fn run_sensory_step(ctx: *mut c_void, batch_meta: BatchMeta) {
    if ctx.is_null() {
        return;
    }
    let Some(api) = API.get() else {
        return;
    };

    ACTIVE_CTX_PTR.store(ctx as usize, Ordering::Relaxed);

    let needs_model_info = STATE
        .lock()
        .map(|st| {
            st.contexts
                .get(&(ctx as usize))
                .map(|c| c.model.is_none())
                .unwrap_or(true)
        })
        .unwrap_or(false);

    let queried_model = if needs_model_info {
        api.query_model_info(ctx as *const c_void)
    } else {
        None
    };

    let (plan, probe_layer_val, log_msg) = {
        let Ok(mut st) = STATE.lock() else {
            return;
        };
        let is_first_few = st.total_decode_calls < 5;
        let plan = st.compute_step(ctx as usize, queried_model.clone(), batch_meta);
        let probe_l = if st.telemetry_enabled {
            st.effective_probe_layer()
        } else {
            -1
        };
        let log = if is_first_few {
            Some(format!(
                "[SensoryBridge] Intercepted decode #{} | ctx={:p} | n_tok={} seq={:?} | model={:?}",
                st.total_decode_calls, ctx, batch_meta.n_tokens, batch_meta.seq_id, queried_model
            ))
        } else {
            None
        };
        (plan, probe_l, log)
    };

    PROBE_LAYER.store(probe_layer_val, Ordering::Relaxed);

    if let Some(msg) = log_msg {
        println!("{}", msg);
    }

    // Apply cvec steering mode if changed (requires our upgraded llama.dll)
    if let Some(mode) = plan.set_mode {
        if let Some(set_mode_fn) = api.set_cvec_mode {
            if let Some(sync_fn) = api.synchronize {
                sync_fn(ctx);
            }
            let rc = set_mode_fn(ctx, mode.to_ffi());
            println!("[SensoryBridge] Set cvec mode = {:?} (rc={})", mode, rc);
        }
    }

    // Attach or detach live proprioception callback on demand
    if let Some(enable_cb) = plan.set_eval_cb {
        if let Some(set_cb_fn) = api.set_eval_callback {
            if let Some(sync_fn) = api.synchronize {
                sync_fn(ctx);
            }
            if enable_cb {
                set_cb_fn(ctx, Some(proprioception_eval_cb), std::ptr::null_mut());
                println!(
                    "[SensoryBridge] Enabled live proprioception callback on l_out-{}",
                    probe_layer_val
                );
            } else {
                set_cb_fn(ctx, None, std::ptr::null_mut());
                println!("[SensoryBridge] Disabled live proprioception callback");
            }
        }
    }

    match plan.action {
        StepAction::None => {}
        StepAction::Clear { n_embd } => {
            if let Some(sync_fn) = api.synchronize {
                sync_fn(ctx);
            }
            let rc = (api.set_cvec)(ctx, std::ptr::null(), 0, n_embd, -1, -1);
            if let Ok(mut st) = STATE.lock() {
                st.record_cvec_rc(ctx as usize, rc);
            }
            println!("[SensoryBridge] Cleared active control vector (rc={})", rc);
        }
        StepAction::Apply {
            data,
            n_embd,
            il_start,
            il_end,
        } => {
            if let Some(sync_fn) = api.synchronize {
                sync_fn(ctx);
            }
            let rc = (api.set_cvec)(
                ctx,
                data.as_ptr(),
                data.len(),
                n_embd,
                il_start,
                il_end,
            );
            if let Ok(mut st) = STATE.lock() {
                let first_upload = st.total_cvec_uploads == 1;
                st.record_cvec_rc(ctx as usize, rc);
                if rc != 0 || first_upload {
                    println!(
                        "[SensoryBridge] Applied live cvec layers {}..={} (n_embd={}, len={}, rc={})",
                        il_start,
                        il_end,
                        n_embd,
                        data.len(),
                        rc
                    );
                }
            }
        }
    }
}

unsafe extern "C" fn hooked_llama_process(
    ctx: *mut c_void,
    process_type: i32,
    batch: *mut c_void,
) -> i32 {
    if process_type == LLAMA_PROCESS_TYPE_DECODE && !ctx.is_null() && !batch.is_null() {
        let already_in = IN_DECODE_HOOK.with(|flag| {
            let prev = flag.get();
            if !prev {
                flag.set(true);
            }
            prev
        });

        if !already_in {
            let batch_meta = if let Some(api) = API.get() {
                let n_tokens = api
                    .batch_ext_n_tokens
                    .map(|f| f(batch as *const c_void))
                    .unwrap_or(1);
                let seq_id = if n_tokens > 0 {
                    api.batch_ext_get_seq_id
                        .map(|f| f(batch as *const c_void, 0))
                        .filter(|&s| s >= 0)
                } else {
                    None
                };
                BatchMeta { n_tokens, seq_id }
            } else {
                BatchMeta::default()
            };

            run_sensory_step(ctx, batch_meta);
            let res = match ORIG_PROCESS.get() {
                Some(orig) => orig(ctx, process_type, batch),
                None => -1,
            };
            IN_DECODE_HOOK.with(|flag| flag.set(false));
            return res;
        }
    }

    match ORIG_PROCESS.get() {
        Some(orig) => orig(ctx, process_type, batch),
        None => -1,
    }
}

unsafe extern "C" fn hooked_llama_decode(ctx: *mut c_void, batch: LlamaBatch) -> i32 {
    if !ctx.is_null() {
        let already_in = IN_DECODE_HOOK.with(|flag| {
            let prev = flag.get();
            if !prev {
                flag.set(true);
            }
            prev
        });

        if !already_in {
            let seq_id = if batch.n_tokens > 0
                && !batch.seq_id.is_null()
                && !(*batch.seq_id).is_null()
            {
                Some(**batch.seq_id)
            } else {
                None
            };
            let meta = BatchMeta {
                n_tokens: batch.n_tokens,
                seq_id,
            };
            run_sensory_step(ctx, meta);
            let res = match ORIG_DECODE.get() {
                Some(orig) => orig(ctx, batch),
                None => -1,
            };
            IN_DECODE_HOOK.with(|flag| flag.set(false));
            return res;
        }
    }

    match ORIG_DECODE.get() {
        Some(orig) => orig(ctx, batch),
        None => -1,
    }
}

#[derive(Deserialize)]
struct LoadSenseReq {
    name: String,
    gguf_path: String,
    il_start: Option<i32>,
    il_end: Option<i32>,
}

#[derive(Deserialize)]
struct LoadDirReq {
    dir: String,
}

#[derive(Deserialize)]
struct UnloadSenseReq {
    name: String,
}

#[derive(Deserialize)]
struct PulseReq {
    sense: String,
    #[serde(default)]
    onset: usize,
    #[serde(default)]
    attack: usize,
    #[serde(default)]
    sustain: usize,
    #[serde(default = "default_strength")]
    strength: f32,
    #[serde(default = "default_tokens")]
    tokens: usize,
    #[serde(default = "default_decay")]
    decay: f32,
    #[serde(default)]
    il_start: Option<i32>,
    #[serde(default)]
    il_end: Option<i32>,
    #[serde(default = "default_min_strength")]
    min_strength: f32,
    #[serde(default)]
    seq_id: Option<i32>,
    #[serde(default)]
    target_cos: Option<f32>,
}

#[derive(Deserialize)]
struct AmbientReq {
    sense: String,
    strength: f32,
}

#[derive(Deserialize)]
struct ConfigReq {
    il_start: Option<i32>,
    il_end: Option<i32>,
    update_interval: Option<usize>,
    mode: Option<CvecMode>,
    decode_only: Option<bool>,
    keep_warm: Option<bool>,
}

#[derive(Deserialize)]
struct TelemetryReq {
    enabled: bool,
    probe_layer: Option<i32>,
}

#[derive(Deserialize, Default)]
struct ClearReq {
    #[serde(default)]
    impulses_only: bool,
    #[serde(default)]
    hard: bool,
}

fn default_strength() -> f32 {
    2.0
}
fn default_tokens() -> usize {
    24
}
fn default_decay() -> f32 {
    0.90
}

struct SseReader {
    rx: mpsc::Receiver<String>,
    buf: Vec<u8>,
    pos: usize,
}

impl Read for SseReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(msg) => {
                    self.buf = msg.into_bytes();
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let avail = &self.buf[self.pos..];
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.pos += n;
        Ok(n)
    }
}

fn bind_http_server() -> Result<(Server, u16), String> {
    let base_port: u16 = std::env::var("SENSORY_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(7777);

    let mut last_err = String::new();
    for offset in 0..16u16 {
        let port = base_port.saturating_add(offset);
        match Server::http(("0.0.0.0", port)) {
            Ok(server) => return Ok((server, port)),
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(format!(
        "Could not bind any port in {}..{}: {}",
        base_port,
        base_port.saturating_add(16),
        last_err
    ))
}

unsafe fn install_hooks(api: &LlamaApi) -> Result<Vec<(String, usize)>, String> {
    let mut installed = Vec::new();
    let mut detours = DETOURS
        .lock()
        .map_err(|_| "DETOURS mutex poisoned".to_string())?;

    if let Some(addr) = api.process_addr {
        let detour = RawDetour::new(addr as *const (), hooked_llama_process as *const ())
            .map_err(|e| format!("Failed to create detour on llama_process: {:?}", e))?;
        detour
            .enable()
            .map_err(|e| format!("Failed to enable detour on llama_process: {:?}", e))?;
        let orig: FnLlamaProcess = std::mem::transmute(detour.trampoline());
        let _ = ORIG_PROCESS.set(orig);
        detours.push(detour);
        installed.push(("llama_process".to_string(), addr as usize));
    }

    if let Some(addr) = api.decode_addr {
        match RawDetour::new(addr as *const (), hooked_llama_decode as *const ()) {
            Ok(detour) => match detour.enable() {
                Ok(()) => {
                    let orig: FnLlamaDecode = std::mem::transmute(detour.trampoline());
                    let _ = ORIG_DECODE.set(orig);
                    detours.push(detour);
                    installed.push(("llama_decode".to_string(), addr as usize));
                }
                Err(e) => {
                    eprintln!("[SensoryBridge] Warning: could not enable llama_decode hook: {:?}", e);
                }
            },
            Err(e) => {
                eprintln!("[SensoryBridge] Warning: could not create llama_decode hook: {:?}", e);
            }
        }
    }

    if installed.is_empty() {
        return Err("No decode hooks could be installed".to_string());
    }

    Ok(installed)
}

unsafe fn init_bridge() {
    if GetConsoleWindow().is_null() {
        let _ = AllocConsole();
    }

    let my_pid = std::process::id();
    println!("[SensoryBridge PID={}] Resolving llama.dll & ggml-base.dll C API exports...", my_pid);

    let api = match LlamaApi::resolve() {
        Ok(api) => api,
        Err(e) => {
            eprintln!("[SensoryBridge PID={}] FATAL: {}", my_pid, e);
            return;
        }
    };

    println!(
        "[SensoryBridge PID={}] Native capabilities: cvec_mode={} eval_cb={} batch_ext_info={} tensor_get={}",
        my_pid,
        api.set_cvec_mode.is_some(),
        api.set_eval_callback.is_some(),
        api.batch_ext_n_tokens.is_some(),
        api.tensor_get.is_some(),
    );

    let _ = API.set(api);

    let hooked = match install_hooks(&api) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("[SensoryBridge PID={}] FATAL: {}", my_pid, e);
            return;
        }
    };

    if let Ok(mut st) = STATE.lock() {
        st.hooked_targets = hooked.clone();
        if let Ok(auto_dir) = std::env::var("SENSORY_SENSES_DIR") {
            if !auto_dir.trim().is_empty() {
                match st.load_dir(auto_dir.trim()) {
                    Ok(res) => println!(
                        "[SensoryBridge PID={}] Auto-loaded {} sense(s) from '{}' (skipped={}, errors={})",
                        my_pid,
                        res.loaded.len(),
                        res.dir,
                        res.skipped.len(),
                        res.errors.len()
                    ),
                    Err(e) => eprintln!(
                        "[SensoryBridge PID={}] SENSORY_SENSES_DIR auto-load failed: {}",
                        my_pid, e
                    ),
                }
            }
        }
    }

    for (name, addr) in &hooked {
        println!("[SensoryBridge PID={}] Hooked `{}` @ 0x{:x}", my_pid, name, addr);
    }

    let (server, port) = match bind_http_server() {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("[SensoryBridge PID={}] FATAL: {}", my_pid, e);
            return;
        }
    };

    println!(
        "[SensoryBridge PID={}] HTTP REST API + SSE live at http://127.0.0.1:{}",
        my_pid, port
    );

    let json_header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    let cors_header = Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap();

    for mut req in server.incoming_requests() {
        let url = req.url().split('?').next().unwrap_or("").to_string();
        let method = req.method().clone();

        if method == Method::Options {
            let resp = Response::empty(StatusCode(204))
                .with_header(cors_header.clone())
                .with_header(
                    Header::from_bytes(
                        &b"Access-Control-Allow-Methods"[..],
                        &b"GET, POST, OPTIONS"[..],
                    )
                    .unwrap(),
                )
                .with_header(
                    Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"Content-Type"[..])
                        .unwrap(),
                );
            let _ = req.respond(resp);
            continue;
        }

        // Live Server-Sent Events stream (handled in its own thread so REST stays responsive)
        if method == Method::Get && url == "/telemetry/stream" {
            let (tx, rx) = mpsc::sync_channel::<String>(64);
            let _ = tx.try_send(": connected\n\n".to_string());
            if let Ok(mut clients) = SSE_CLIENTS.lock() {
                clients.push(tx);
            }
            if let Ok(mut st) = STATE.lock() {
                st.telemetry_enabled = true;
                PROBE_LAYER.store(st.effective_probe_layer(), Ordering::Relaxed);
            }
            let cors_clone = cors_header.clone();
            std::thread::spawn(move || {
                let reader = SseReader {
                    rx,
                    buf: Vec::new(),
                    pos: 0,
                };
                let resp = Response::new(
                    StatusCode(200),
                    vec![
                        Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..]).unwrap(),
                        Header::from_bytes(&b"Cache-Control"[..], &b"no-cache"[..]).unwrap(),
                        cors_clone,
                    ],
                    reader,
                    None,
                    None,
                );
                let _ = req.respond(resp);
            });
            continue;
        }

        let (status_code, reply) = match (method, url.as_str()) {
            (Method::Get, "/status") => match STATE.lock() {
                Ok(st) => {
                    let primary_addr = st.hooked_targets.first().map(|(_, a)| *a).unwrap_or(0);
                    let (eff_start, eff_end) = st.effective_layer_bounds();
                    let hooked_targets: Vec<_> = st
                        .hooked_targets
                        .iter()
                        .map(|(n, a)| serde_json::json!({"symbol": n, "addr": format!("0x{:x}", a)}))
                        .collect();
                    let caps = API.get().map(|a| {
                        serde_json::json!({
                            "cvec_mode": a.set_cvec_mode.is_some(),
                            "eval_callback": a.set_eval_callback.is_some(),
                            "batch_ext_info": a.batch_ext_n_tokens.is_some(),
                            "tensor_get": a.tensor_get.is_some(),
                        })
                    });
                    (
                        200,
                        serde_json::json!({
                            "status": "hooked",
                            "worker_pid": my_pid,
                            "port": port,
                            "capabilities": caps,
                            "hooked_target_addr": format!("0x{:x}", primary_addr),
                            "hooked_targets": hooked_targets,
                            "total_decode_calls": st.total_decode_calls,
                            "tokens_intercepted": st.total_tokens_hooked,
                            "cvec_uploads": st.total_cvec_uploads,
                            "cvec_clears": st.total_cvec_clears,
                            "skipped_ctx_calls": st.skipped_ctx_calls,
                            "skipped_prefill_calls": st.skipped_prefill_calls,
                            "last_ctx_ptr": format!("0x{:x}", st.last_ctx_ptr),
                            "last_cvec_rc": st.last_cvec_rc,
                            "cvec_mode": st.cvec_mode,
                            "decode_only": st.decode_only,
                            "keep_warm": st.keep_warm,
                            "telemetry_enabled": st.telemetry_enabled,
                            "probe_layer": st.effective_probe_layer(),
                            "latest_cosines": st.latest_cosines,
                            "il_start": eff_start,
                            "il_end": eff_end,
                            "il_start_override": st.il_start,
                            "il_end_override": st.il_end,
                            "update_interval": st.update_interval,
                            "model": st.primary_model_info(),
                            "contexts": st.context_summaries(),
                            "loaded_senses": st.senses.keys().collect::<Vec<_>>(),
                            "sense_details": st.sense_summaries(),
                            "ambient": st.ambient,
                            "active_impulses": st.active_impulses,
                        })
                        .to_string(),
                    )
                }
                Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
            },
            (Method::Get, "/telemetry") => match STATE.lock() {
                Ok(st) => (
                    200,
                    serde_json::json!({
                        "enabled": st.telemetry_enabled,
                        "probe_layer": st.effective_probe_layer(),
                        "latest_cosines": st.latest_cosines,
                        "latest": st.telemetry_history.back(),
                        "history": st.telemetry_history,
                    })
                    .to_string(),
                ),
                Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
            },
            (Method::Post, "/telemetry") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                match serde_json::from_str::<TelemetryReq>(&body) {
                    Ok(cfg) => match STATE.lock() {
                        Ok(mut st) => {
                            st.telemetry_enabled = cfg.enabled;
                            if let Some(pl) = cfg.probe_layer {
                                st.probe_layer = if pl <= 0 { None } else { Some(pl) };
                            }
                            let eff_pl = st.effective_probe_layer();
                            PROBE_LAYER.store(if cfg.enabled { eff_pl } else { -1 }, Ordering::Relaxed);
                            (
                                200,
                                serde_json::json!({
                                    "ok": true,
                                    "enabled": st.telemetry_enabled,
                                    "probe_layer": eff_pl,
                                })
                                .to_string(),
                            )
                        }
                        Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
                    },
                    Err(e) => (400, serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
                }
            }
            (Method::Post, "/load") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                match serde_json::from_str::<LoadSenseReq>(&body) {
                    Ok(cfg) => match STATE.lock() {
                        Ok(mut st) => match st.load_gguf_cvec(
                            &cfg.name,
                            &cfg.gguf_path,
                            cfg.il_start,
                            cfg.il_end,
                        ) {
                            Ok(msg) => (
                                200,
                                serde_json::json!({
                                    "ok": true,
                                    "worker_pid": my_pid,
                                    "message": msg
                                })
                                .to_string(),
                            ),
                            Err(err) => (400, serde_json::json!({"ok": false, "error": err}).to_string()),
                        },
                        Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
                    },
                    Err(e) => (400, serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
                }
            }
            (Method::Post, "/load-dir") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                match serde_json::from_str::<LoadDirReq>(&body) {
                    Ok(cfg) => match STATE.lock() {
                        Ok(mut st) => match st.load_dir(&cfg.dir) {
                            Ok(res) => {
                                println!(
                                    "[SensoryBridge PID={}] Loaded {} sense(s) from '{}'",
                                    my_pid,
                                    res.loaded.len(),
                                    res.dir
                                );
                                (
                                    200,
                                    serde_json::json!({
                                        "ok": true,
                                        "worker_pid": my_pid,
                                        "dir": res.dir,
                                        "loaded": res.loaded,
                                        "skipped": res.skipped,
                                        "errors": res.errors,
                                    })
                                    .to_string(),
                                )
                            }
                            Err(err) => (400, serde_json::json!({"ok": false, "error": err}).to_string()),
                        },
                        Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
                    },
                    Err(e) => (400, serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
                }
            }
            (Method::Post, "/unload") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                match serde_json::from_str::<UnloadSenseReq>(&body) {
                    Ok(cfg) => match STATE.lock() {
                        Ok(mut st) => {
                            let removed = st.unload_sense(&cfg.name);
                            (
                                200,
                                serde_json::json!({"ok": true, "removed": removed, "name": cfg.name})
                                    .to_string(),
                            )
                        }
                        Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
                    },
                    Err(e) => (400, serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
                }
            }
            (Method::Post, "/pulse") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                match serde_json::from_str::<PulseReq>(&body) {
                    Ok(p) => {
                        if !p.strength.is_finite() || !p.decay.is_finite() || !p.min_strength.is_finite() {
                            (
                                400,
                                serde_json::json!({"ok": false, "error": "strength, decay, and min_strength must be finite"})
                                    .to_string(),
                            )
                        } else if p.tokens == 0 && p.attack == 0 && p.sustain == 0 {
                            (
                                400,
                                serde_json::json!({"ok": false, "error": "pulse duration must be >= 1"})
                                    .to_string(),
                            )
                        } else {
                            match STATE.lock() {
                                Ok(mut st) => {
                                    if !st.senses.contains_key(&p.sense) {
                                        (
                                            404,
                                            serde_json::json!({
                                                "ok": false,
                                                "error": format!("Sense '{}' not loaded", p.sense)
                                            })
                                            .to_string(),
                                        )
                                    } else {
                                        let imp = Impulse {
                                            name: p.sense,
                                            onset: p.onset,
                                            attack: p.attack,
                                            attack_elapsed: 0,
                                            sustain: p.sustain,
                                            strength: p.strength,
                                            decay: p.decay,
                                            remaining: p.tokens,
                                            il_start: p.il_start.map(|v| v.max(1)),
                                            il_end: p.il_end.map(|v| v.max(1)),
                                            min_strength: p.min_strength.max(0.0),
                                            seq_id: p.seq_id,
                                            target_cos: p.target_cos,
                                        };
                                        st.active_impulses.push(imp.clone());
                                        println!("[SensoryBridge PID={}] Queued Pulse: {:?}", my_pid, imp);
                                        (
                                            200,
                                            serde_json::json!({
                                                "ok": true,
                                                "worker_pid": my_pid,
                                                "queued": imp
                                            })
                                            .to_string(),
                                        )
                                    }
                                }
                                Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
                            }
                        }
                    }
                    Err(e) => (400, serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
                }
            }
            (Method::Post, "/ambient") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                match serde_json::from_str::<AmbientReq>(&body) {
                    Ok(a) => {
                        if !a.strength.is_finite() {
                            (400, serde_json::json!({"ok": false, "error": "strength must be finite"}).to_string())
                        } else {
                            match STATE.lock() {
                                Ok(mut st) => {
                                    if !st.senses.contains_key(&a.sense) {
                                        (
                                            404,
                                            serde_json::json!({
                                                "ok": false,
                                                "error": format!("Sense '{}' not loaded", a.sense)
                                            })
                                            .to_string(),
                                        )
                                    } else {
                                        if a.strength.abs() <= 1e-6 {
                                            st.ambient.remove(&a.sense);
                                        } else {
                                            st.ambient.insert(a.sense.clone(), a.strength);
                                        }
                                        (200, serde_json::json!({"ok": true, "ambient": st.ambient}).to_string())
                                    }
                                }
                                Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
                            }
                        }
                    }
                    Err(e) => (400, serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
                }
            }
            (Method::Post, "/config") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                match serde_json::from_str::<ConfigReq>(&body) {
                    Ok(cfg) => match STATE.lock() {
                        Ok(mut st) => {
                            if let Some(s) = cfg.il_start {
                                st.il_start = if s <= 0 { None } else { Some(s) };
                            }
                            if let Some(e) = cfg.il_end {
                                st.il_end = if e <= 0 { None } else { Some(e) };
                            }
                            if let Some(iv) = cfg.update_interval {
                                st.update_interval = iv.max(1);
                            }
                            if let Some(mode) = cfg.mode {
                                st.cvec_mode = mode;
                            }
                            if let Some(donly) = cfg.decode_only {
                                st.decode_only = donly;
                            }
                            if let Some(kw) = cfg.keep_warm {
                                st.keep_warm = kw;
                            }
                            let (eff_s, eff_e) = st.effective_layer_bounds();
                            (
                                200,
                                serde_json::json!({
                                    "ok": true,
                                    "il_start": eff_s,
                                    "il_end": eff_e,
                                    "update_interval": st.update_interval,
                                    "mode": st.cvec_mode,
                                    "decode_only": st.decode_only,
                                    "keep_warm": st.keep_warm,
                                })
                                .to_string(),
                            )
                        }
                        Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
                    },
                    Err(e) => (400, serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
                }
            }
            (Method::Post, "/clear") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                let opts = serde_json::from_str::<ClearReq>(&body).unwrap_or_default();
                match STATE.lock() {
                    Ok(mut st) => {
                        st.active_impulses.clear();
                        if !opts.impulses_only {
                            st.ambient.clear();
                        }
                        if opts.hard {
                            st.hard_clear_requested = true;
                        }
                        (200, serde_json::json!({"ok": true, "cleared": true, "hard": opts.hard}).to_string())
                    }
                    Err(_) => (500, serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string()),
                }
            }
            _ => (
                404,
                serde_json::json!({
                    "error": "Endpoints: GET /status, GET /telemetry, GET /telemetry/stream, POST /telemetry, POST /load, POST /load-dir, POST /unload, POST /pulse, POST /ambient, POST /config, POST /clear"
                })
                .to_string(),
            ),
        };

        let _ = req.respond(
            Response::from_string(reply)
                .with_status_code(StatusCode(status_code))
                .with_header(json_header.clone())
                .with_header(cors_header.clone()),
        );
    }
}

unsafe extern "system" fn init_thread_proc(_param: *mut c_void) -> u32 {
    let _ = std::panic::catch_unwind(|| {
        init_bridge();
    });
    0
}

#[no_mangle]
pub unsafe extern "system" fn DllMain(
    hinst_dll: HINSTANCE,
    fdw_reason: u32,
    _lpv_reserved: *mut c_void,
) -> BOOL {
    match fdw_reason {
        DLL_PROCESS_ATTACH => {
            DisableThreadLibraryCalls(hinst_dll);
            let h_thread = CreateThread(
                std::ptr::null(),
                0,
                Some(init_thread_proc),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
            );
            if !h_thread.is_null() {
                CloseHandle(h_thread);
            }
        }
        DLL_PROCESS_DETACH => {
            if let Ok(mut detours) = DETOURS.lock() {
                for d in detours.iter() {
                    let _ = d.disable();
                }
                detours.clear();
            }
        }
        _ => {}
    }
    1
}
