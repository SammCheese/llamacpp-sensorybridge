use std::ffi::{c_char, c_void, CStr, CString};
#[cfg(windows)]
use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Module32First, Module32Next, MODULEENTRY32, TH32CS_SNAPMODULE,
};
#[cfg(windows)]
use windows_sys::Win32::System::LibraryLoader::GetProcAddress;

#[cfg(windows)]
const LLAMA_LIB: &str = "llama.dll";
#[cfg(not(windows))]
const LLAMA_LIB: &str = "libllama.so";

#[cfg(windows)]
const GGML_BASE_LIB: &str = "ggml-base.dll";
#[cfg(not(windows))]
const GGML_BASE_LIB: &str = "libggml-base.so";

// Matches include/llama.h: enum llama_process_type
pub const LLAMA_PROCESS_TYPE_ENCODE: i32 = 0;
pub const LLAMA_PROCESS_TYPE_DECODE: i32 = 1;

// Matches include/llama.h: enum llama_cvec_mode
pub const LLAMA_CVEC_MODE_ADD: i32 = 0;
pub const LLAMA_CVEC_MODE_NORM_PRESERVING: i32 = 1;
pub const LLAMA_CVEC_MODE_CLAMPED: i32 = 2;

pub const GGML_TYPE_F32: i32 = 0;

// Matches include/llama.h: struct llama_batch (56 bytes on x64)
#[repr(C)]
pub struct LlamaBatch {
    pub n_tokens: i32,
    pub token: *mut i32,
    pub embd: *mut f32,
    pub pos: *mut i32,
    pub n_seq_id: *mut i32,
    pub seq_id: *mut *mut i32,
    pub logits: *mut i8,
}

// Matches ggml/include/ggml.h: struct ggml_tensor (x64)
#[repr(C)]
pub struct GgmlTensor {
    pub ttype: i32,
    pub _pad0: i32,
    pub buffer: *mut c_void,
    pub ne: [i64; 4],
    pub nb: [usize; 4],
    pub op: i32,
    pub op_params: [i32; 16],
    pub flags: i32,
    pub src: [*mut c_void; 10],
    pub view_src: *mut c_void,
    pub view_offs: usize,
    pub data: *mut c_void,
    pub name: [c_char; 64],
    pub extra: *mut c_void,
    pub padding: [i8; 8],
}

pub type FnLlamaProcess =
    unsafe extern "C" fn(ctx: *mut c_void, process_type: i32, batch: *mut c_void) -> i32;

pub type FnLlamaDecode = unsafe extern "C" fn(ctx: *mut c_void, batch: LlamaBatch) -> i32;

pub type FnLlamaSetAdapterCvec = unsafe extern "C" fn(
    ctx: *mut c_void,
    data: *const f32,
    len: usize,
    n_embd: i32,
    il_start: i32,
    il_end: i32,
) -> i32;

pub type FnLlamaSetAdapterCvecMode = unsafe extern "C" fn(ctx: *mut c_void, mode: i32) -> i32;

pub type FnGgmlEvalCallback =
    unsafe extern "C" fn(t: *mut GgmlTensor, ask: bool, user_data: *mut c_void) -> bool;

pub type FnLlamaSetEvalCallback = unsafe extern "C" fn(
    ctx: *mut c_void,
    cb_eval: Option<FnGgmlEvalCallback>,
    user_data: *mut c_void,
);

pub type FnLlamaBatchExtNTokens = unsafe extern "C" fn(batch: *const c_void) -> i32;
pub type FnLlamaBatchExtGetSeqId = unsafe extern "C" fn(batch: *const c_void, idx: i32) -> i32;

pub type FnLlamaSynchronize = unsafe extern "C" fn(ctx: *mut c_void);
pub type FnLlamaGetModel = unsafe extern "C" fn(ctx: *const c_void) -> *const c_void;
pub type FnLlamaModelI32 = unsafe extern "C" fn(model: *const c_void) -> i32;
pub type FnLlamaModelDesc =
    unsafe extern "C" fn(model: *const c_void, buf: *mut c_char, buf_size: usize) -> i32;

pub type FnGgmlBackendTensorGet =
    unsafe extern "C" fn(tensor: *const GgmlTensor, data: *mut c_void, offset: usize, size: usize);

#[derive(Clone, Debug, serde::Serialize)]
pub struct ModelInfo {
    pub n_embd: usize,
    pub n_layer: i32,
    pub n_layer_nextn: i32,
    pub desc: String,
}

#[derive(Clone, Copy)]
pub struct LlamaApi {
    pub process_addr: Option<*const u8>,
    pub decode_addr: Option<*const u8>,
    pub set_cvec: FnLlamaSetAdapterCvec,
    pub set_cvec_mode: Option<FnLlamaSetAdapterCvecMode>,
    pub set_eval_callback: Option<FnLlamaSetEvalCallback>,
    pub batch_ext_n_tokens: Option<FnLlamaBatchExtNTokens>,
    pub batch_ext_get_seq_id: Option<FnLlamaBatchExtGetSeqId>,
    pub synchronize: Option<FnLlamaSynchronize>,
    pub get_model: Option<FnLlamaGetModel>,
    pub model_n_embd: Option<FnLlamaModelI32>,
    pub model_n_layer: Option<FnLlamaModelI32>,
    pub model_n_layer_nextn: Option<FnLlamaModelI32>,
    pub model_desc: Option<FnLlamaModelDesc>,
    pub tensor_get: Option<FnGgmlBackendTensorGet>,
}

unsafe impl Send for LlamaApi {}
unsafe impl Sync for LlamaApi {}

impl LlamaApi {
    pub unsafe fn resolve() -> Result<Self, String> {
        let cvec_sym = find_preferred_symbol("llama_set_adapter_cvec", LLAMA_LIB)
            .or_else(|| find_preferred_symbol("llama_apply_adapter_cvec", LLAMA_LIB))
            .ok_or_else(|| "Could not find llama_set_adapter_cvec in loaded modules".to_string())?;

        let process_addr = find_preferred_symbol("llama_process", LLAMA_LIB).map(|(_, a)| a);
        let decode_addr = find_preferred_symbol("llama_decode", LLAMA_LIB).map(|(_, a)| a);

        if process_addr.is_none() && decode_addr.is_none() {
            return Err("Could not find llama_process or llama_decode in loaded modules".to_string());
        }

        let set_cvec_mode = find_preferred_symbol("llama_set_adapter_cvec_mode", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaSetAdapterCvecMode>(a));
        let set_eval_callback = find_preferred_symbol("llama_set_eval_callback", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaSetEvalCallback>(a));
        let batch_ext_n_tokens = find_preferred_symbol("llama_batch_ext_n_tokens", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaBatchExtNTokens>(a));
        let batch_ext_get_seq_id = find_preferred_symbol("llama_batch_ext_get_seq_id", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaBatchExtGetSeqId>(a));
        let synchronize = find_preferred_symbol("llama_synchronize", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaSynchronize>(a));
        let get_model = find_preferred_symbol("llama_get_model", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaGetModel>(a));
        let model_n_embd = find_preferred_symbol("llama_model_n_embd", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaModelI32>(a));
        let model_n_layer = find_preferred_symbol("llama_model_n_layer", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaModelI32>(a));
        let model_n_layer_nextn = find_preferred_symbol("llama_model_n_layer_nextn", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaModelI32>(a));
        let model_desc = find_preferred_symbol("llama_model_desc", LLAMA_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaModelDesc>(a));
        let tensor_get = find_preferred_symbol("ggml_backend_tensor_get", GGML_BASE_LIB)
            .map(|(_, a)| std::mem::transmute::<*const u8, FnGgmlBackendTensorGet>(a));

        Ok(Self {
            process_addr,
            decode_addr,
            set_cvec: std::mem::transmute::<*const u8, FnLlamaSetAdapterCvec>(cvec_sym.1),
            set_cvec_mode,
            set_eval_callback,
            batch_ext_n_tokens,
            batch_ext_get_seq_id,
            synchronize,
            get_model,
            model_n_embd,
            model_n_layer,
            model_n_layer_nextn,
            model_desc,
            tensor_get,
        })
    }

    pub unsafe fn query_model_info(&self, ctx: *const c_void) -> Option<ModelInfo> {
        if ctx.is_null() {
            return None;
        }
        let get_model = self.get_model?;
        let model = get_model(ctx);
        if model.is_null() {
            return None;
        }
        let n_embd = (self.model_n_embd?)(model);
        let n_layer = (self.model_n_layer?)(model);
        // Note: MTP draft models (e.g. gemma4_assistant) have n_layer == 0 and n_layer_nextn > 0!
        if n_embd <= 0 || n_layer < 0 {
            return None;
        }
        let n_layer_nextn = self
            .model_n_layer_nextn
            .map(|f| f(model))
            .unwrap_or(0);

        let desc = if let Some(desc_fn) = self.model_desc {
            let mut buf = [0 as c_char; 256];
            let written = desc_fn(model, buf.as_mut_ptr(), buf.len());
            if written > 0 {
                CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        Some(ModelInfo {
            n_embd: n_embd as usize,
            n_layer,
            n_layer_nextn,
            desc,
        })
    }
}

#[cfg(windows)]
pub unsafe fn find_all_symbol_matches(symbol: &str) -> Vec<(String, *const u8)> {
    let Ok(c_sym) = CString::new(symbol) else {
        return Vec::new();
    };
    let mut matches = Vec::new();

    let snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
    if snap == INVALID_HANDLE_VALUE || snap.is_null() {
        return matches;
    }

    let mut me: MODULEENTRY32 = std::mem::zeroed();
    me.dwSize = std::mem::size_of::<MODULEENTRY32>() as u32;
    if Module32First(snap, &mut me) != 0 {
        loop {
            let mod_name = CStr::from_ptr(me.szModule.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();
            if let Some(addr) = GetProcAddress(me.hModule, c_sym.as_ptr() as *const u8) {
                matches.push((mod_name, addr as *const u8));
            }
            if Module32Next(snap, &mut me) == 0 {
                break;
            }
        }
    }

    CloseHandle(snap);
    matches
}

#[cfg(unix)]
pub unsafe fn find_all_symbol_matches(symbol: &str) -> Vec<(String, *const u8)> {
    let Ok(c_sym) = CString::new(symbol) else {
        return Vec::new();
    };

    struct ScanCtx {
        c_sym_ptr: *const c_char,
        matches: Vec<(String, *const u8)>,
    }

    unsafe extern "C" fn phdr_cb(
        info: *mut libc::dl_phdr_info,
        _size: libc::size_t,
        data: *mut c_void,
    ) -> libc::c_int {
        if info.is_null() || data.is_null() {
            return 0;
        }
        let ctx = &mut *(data as *mut ScanCtx);
        let name_ptr = (*info).dlpi_name;
        if name_ptr.is_null() || *name_ptr == 0 {
            return 0;
        }
        let full_path = CStr::from_ptr(name_ptr).to_string_lossy();
        let base_name = full_path.rsplit('/').next().unwrap_or(full_path.as_ref());
        // Never resolve symbols from our own payload shared library.
        if base_name.to_ascii_lowercase().contains("sensory_payload") {
            return 0;
        }

        let handle = libc::dlopen(name_ptr, libc::RTLD_LAZY | libc::RTLD_NOLOAD);
        if !handle.is_null() {
            let sym = libc::dlsym(handle, ctx.c_sym_ptr);
            libc::dlclose(handle);
            if !sym.is_null() {
                ctx.matches.push((base_name.to_string(), sym as *const u8));
            }
        }
        0
    }

    let mut ctx = ScanCtx {
        c_sym_ptr: c_sym.as_ptr(),
        matches: Vec::new(),
    };
    libc::dl_iterate_phdr(Some(phdr_cb), &mut ctx as *mut ScanCtx as *mut c_void);

    // Fallback for statically-linked or globally-exported symbols (skips our own DSO if LD_PRELOADed)
    if ctx.matches.is_empty() {
        let sym = libc::dlsym(libc::RTLD_NEXT, c_sym.as_ptr());
        if !sym.is_null() {
            ctx.matches.push(("RTLD_NEXT".to_string(), sym as *const u8));
        } else if !matches!(symbol, "llama_process" | "llama_decode") {
            let sym_def = libc::dlsym(libc::RTLD_DEFAULT, c_sym.as_ptr());
            if !sym_def.is_null() {
                ctx.matches
                    .push(("RTLD_DEFAULT".to_string(), sym_def as *const u8));
            }
        }
    }

    ctx.matches
}

fn matches_preferred_module(mod_name: &str, preferred_mod: &str) -> bool {
    if mod_name.eq_ignore_ascii_case(preferred_mod) {
        return true;
    }
    // Match versioned SONAMEs on Unix, e.g. libllama.so.0 or libggml-base.so.0.9
    let lower = mod_name.to_ascii_lowercase();
    let pref_dot = format!("{}.", preferred_mod.to_ascii_lowercase());
    lower.starts_with(&pref_dot)
}

pub unsafe fn find_preferred_symbol(symbol: &str, preferred_mod: &str) -> Option<(String, *const u8)> {
    let matches = find_all_symbol_matches(symbol);
    if let Some(m) = matches
        .iter()
        .find(|(name, _)| matches_preferred_module(name, preferred_mod))
    {
        return Some(m.clone());
    }
    matches.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::matches_preferred_module;

    #[test]
    fn matches_windows_and_unix_sonames() {
        assert!(matches_preferred_module("llama.dll", "llama.dll"));
        assert!(matches_preferred_module("LLAMA.DLL", "llama.dll"));
        assert!(matches_preferred_module("libllama.so", "libllama.so"));
        assert!(matches_preferred_module("libllama.so.0", "libllama.so"));
        assert!(matches_preferred_module(
            "libggml-base.so.0.9.5",
            "libggml-base.so"
        ));
        assert!(!matches_preferred_module("libllama-extra.so", "libllama.so"));
        assert!(!matches_preferred_module(
            "libsensory_payload.so",
            "libllama.so"
        ));
    }
}
