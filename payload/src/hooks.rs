use crate::engine::{BatchMeta, StepAction};
use crate::ffi::{
    FnLlamaDecode, FnLlamaProcess, GgmlTensor, LlamaApi, LlamaBatch, GGML_TYPE_F32,
    LLAMA_PROCESS_TYPE_DECODE,
};
use crate::server::broadcast_sse;
use crate::{ACTIVE_CTX_PTR, API, PROBE_LAYER, STATE};
#[cfg(windows)]
use once_cell::sync::Lazy;
#[cfg(windows)]
use retour::RawDetour;
use std::cell::Cell;
use std::ffi::{c_void, CStr};
use std::sync::atomic::Ordering;
#[cfg(windows)]
use std::sync::Mutex;
use std::sync::OnceLock;

static ORIG_PROCESS: OnceLock<FnLlamaProcess> = OnceLock::new();
static ORIG_DECODE: OnceLock<FnLlamaDecode> = OnceLock::new();
#[cfg(windows)]
static DETOURS: Lazy<Mutex<Vec<RawDetour>>> = Lazy::new(|| Mutex::new(Vec::new()));

thread_local! {
    static IN_DECODE_HOOK: Cell<bool> = const { Cell::new(false) };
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

    // Apply cvec steering mode if changed (requires our upgraded llama library)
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

#[cfg(windows)]
pub unsafe fn install_hooks(api: &LlamaApi) -> Result<Vec<(String, usize)>, String> {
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
                    eprintln!(
                        "[SensoryBridge] Warning: could not enable llama_decode hook: {:?}",
                        e
                    );
                }
            },
            Err(e) => {
                eprintln!(
                    "[SensoryBridge] Warning: could not create llama_decode hook: {:?}",
                    e
                );
            }
        }
    }

    if installed.is_empty() {
        return Err("No decode hooks could be installed".to_string());
    }

    Ok(installed)
}

#[cfg(not(windows))]
pub unsafe fn install_hooks(api: &LlamaApi) -> Result<Vec<(String, usize)>, String> {
    let mut installed = Vec::new();
    if let Some(addr) = api.process_addr {
        let orig: FnLlamaProcess = std::mem::transmute(addr);
        let _ = ORIG_PROCESS.set(orig);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let patched = crate::elf_got::patch_symbol(
            "llama_process",
            hooked_llama_process as *const () as usize,
            llama_process as *const () as usize,
        );
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let patched = 0usize;
        let label = if patched > 0 {
            format!("llama_process (GOT x{})", patched)
        } else {
            "llama_process (LD_PRELOAD)".to_string()
        };
        installed.push((label, addr as usize));
    }
    if let Some(addr) = api.decode_addr {
        let orig: FnLlamaDecode = std::mem::transmute(addr);
        let _ = ORIG_DECODE.set(orig);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let patched = crate::elf_got::patch_symbol(
            "llama_decode",
            hooked_llama_decode as *const () as usize,
            llama_decode as *const () as usize,
        );
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let patched = 0usize;
        let label = if patched > 0 {
            format!("llama_decode (GOT x{})", patched)
        } else {
            "llama_decode (LD_PRELOAD)".to_string()
        };
        installed.push((label, addr as usize));
    }
    if installed.is_empty() {
        return Err("No decode symbols could be hooked".to_string());
    }
    Ok(installed)
}

pub unsafe fn disable_hooks() {
    #[cfg(windows)]
    if let Ok(mut detours) = DETOURS.lock() {
        for d in detours.iter() {
            let _ = d.disable();
        }
        detours.clear();
    }
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    crate::elf_got::restore_all();
}

#[cfg(unix)]
#[no_mangle]
pub unsafe extern "C" fn llama_process(
    ctx: *mut c_void,
    process_type: i32,
    batch: *mut c_void,
) -> i32 {
    if ORIG_PROCESS.get().is_none() {
        let sym = libc::dlsym(
            libc::RTLD_NEXT,
            b"llama_process\0".as_ptr() as *const std::ffi::c_char,
        );
        if !sym.is_null() {
            let orig: FnLlamaProcess = std::mem::transmute(sym);
            let _ = ORIG_PROCESS.set(orig);
        }
    }
    hooked_llama_process(ctx, process_type, batch)
}

#[cfg(unix)]
#[no_mangle]
pub unsafe extern "C" fn llama_decode(ctx: *mut c_void, batch: LlamaBatch) -> i32 {
    if ORIG_DECODE.get().is_none() {
        let sym = libc::dlsym(
            libc::RTLD_NEXT,
            b"llama_decode\0".as_ptr() as *const std::ffi::c_char,
        );
        if !sym.is_null() {
            let orig: FnLlamaDecode = std::mem::transmute(sym);
            let _ = ORIG_DECODE.set(orig);
        }
    }
    hooked_llama_decode(ctx, batch)
}
