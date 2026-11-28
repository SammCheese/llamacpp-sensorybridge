#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod elf_got;
pub mod engine;
pub mod ffi;
pub mod gguf;
mod hooks;
mod server;

use engine::SensoryState;
use ffi::LlamaApi;
use once_cell::sync::Lazy;
use std::sync::atomic::{AtomicI32, AtomicUsize};
use std::sync::{Mutex, OnceLock};
#[cfg(windows)]
use std::ffi::c_void;
#[cfg(windows)]
use windows_sys::core::BOOL;
#[cfg(windows)]
use windows_sys::Win32::Foundation::{CloseHandle, HINSTANCE};
#[cfg(windows)]
use windows_sys::Win32::System::Console::{AllocConsole, GetConsoleWindow};
#[cfg(windows)]
use windows_sys::Win32::System::LibraryLoader::DisableThreadLibraryCalls;
#[cfg(windows)]
use windows_sys::Win32::System::SystemServices::{DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::CreateThread;

pub(crate) static STATE: Lazy<Mutex<SensoryState>> = Lazy::new(|| Mutex::new(SensoryState::new()));
pub(crate) static API: OnceLock<LlamaApi> = OnceLock::new();
// Fast lock-free probe config read inside ggml_backend_sched_eval_callback
pub(crate) static PROBE_LAYER: AtomicI32 = AtomicI32::new(-1);
pub(crate) static ACTIVE_CTX_PTR: AtomicUsize = AtomicUsize::new(0);

unsafe fn resolve_api_with_retry() -> Result<LlamaApi, String> {
    #[cfg(windows)]
    {
        LlamaApi::resolve()
    }
    #[cfg(unix)]
    {
        // On Linux (especially with LD_PRELOAD), libllama.so may finish loading shortly after
        // our constructor runs. Poll briefly before giving up.
        let mut last_err = String::new();
        for attempt in 0..60 {
            match LlamaApi::resolve() {
                Ok(api) => return Ok(api),
                Err(e) => {
                    last_err = e;
                    if attempt < 59 {
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                }
            }
        }
        Err(last_err)
    }
}

unsafe fn init_bridge() {
    #[cfg(windows)]
    if GetConsoleWindow().is_null() {
        let _ = AllocConsole();
    }

    let my_pid = std::process::id();
    #[cfg(windows)]
    println!(
        "[SensoryBridge PID={}] Resolving llama.dll & ggml-base.dll C API exports...",
        my_pid
    );
    #[cfg(not(windows))]
    println!(
        "[SensoryBridge PID={}] Resolving libllama.so & libggml-base.so C API exports...",
        my_pid
    );

    let api = match resolve_api_with_retry() {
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

    let hooked = match hooks::install_hooks(&api) {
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
        println!(
            "[SensoryBridge PID={}] Hooked `{}` @ 0x{:x}",
            my_pid, name, addr
        );
    }

    server::run_http_server(my_pid);
}

#[cfg(windows)]
unsafe extern "system" fn init_thread_proc(_param: *mut c_void) -> u32 {
    let _ = std::panic::catch_unwind(|| {
        init_bridge();
    });
    0
}

#[cfg(windows)]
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
            hooks::disable_hooks();
        }
        _ => {}
    }
    1
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn linux_ctor() {
    let _ = std::thread::Builder::new()
        .name("sensory-bridge".to_string())
        .spawn(|| {
            let _ = std::panic::catch_unwind(|| {
                init_bridge();
            });
        });
}

#[cfg(target_os = "linux")]
#[used]
#[link_section = ".init_array"]
static LINUX_CTOR: unsafe extern "C" fn() = linux_ctor;

#[cfg(target_os = "linux")]
unsafe extern "C" fn linux_dtor() {
    hooks::disable_hooks();
}

#[cfg(target_os = "linux")]
#[used]
#[link_section = ".fini_array"]
static LINUX_DTOR: unsafe extern "C" fn() = linux_dtor;
