use std::ffi::{c_void, CStr, CString};
use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Module32First, Module32Next, MODULEENTRY32, TH32CS_SNAPMODULE,
};
use windows_sys::Win32::System::LibraryLoader::GetProcAddress;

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
    pub name: [i8; 64],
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
    unsafe extern "C" fn(model: *const c_void, buf: *mut i8, buf_size: usize) -> i32;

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
        let cvec_sym = find_preferred_symbol("llama_set_adapter_cvec", "llama.dll")
            .or_else(|| find_preferred_symbol("llama_apply_adapter_cvec", "llama.dll"))
            .ok_or_else(|| "Could not find llama_set_adapter_cvec in loaded modules".to_string())?;

        let process_addr = find_preferred_symbol("llama_process", "llama.dll").map(|(_, a)| a);
        let decode_addr = find_preferred_symbol("llama_decode", "llama.dll").map(|(_, a)| a);

        if process_addr.is_none() && decode_addr.is_none() {
            return Err("Could not find llama_process or llama_decode in loaded modules".to_string());
        }

        let set_cvec_mode = find_preferred_symbol("llama_set_adapter_cvec_mode", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaSetAdapterCvecMode>(a));
        let set_eval_callback = find_preferred_symbol("llama_set_eval_callback", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaSetEvalCallback>(a));
        let batch_ext_n_tokens = find_preferred_symbol("llama_batch_ext_n_tokens", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaBatchExtNTokens>(a));
        let batch_ext_get_seq_id = find_preferred_symbol("llama_batch_ext_get_seq_id", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaBatchExtGetSeqId>(a));
        let synchronize = find_preferred_symbol("llama_synchronize", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaSynchronize>(a));
        let get_model = find_preferred_symbol("llama_get_model", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaGetModel>(a));
        let model_n_embd = find_preferred_symbol("llama_model_n_embd", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaModelI32>(a));
        let model_n_layer = find_preferred_symbol("llama_model_n_layer", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaModelI32>(a));
        let model_n_layer_nextn = find_preferred_symbol("llama_model_n_layer_nextn", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaModelI32>(a));
        let model_desc = find_preferred_symbol("llama_model_desc", "llama.dll")
            .map(|(_, a)| std::mem::transmute::<*const u8, FnLlamaModelDesc>(a));
        let tensor_get = find_preferred_symbol("ggml_backend_tensor_get", "ggml-base.dll")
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
            let mut buf = [0i8; 256];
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
            let mod_name = CStr::from_ptr(me.szModule.as_ptr() as *const i8)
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

pub unsafe fn find_preferred_symbol(symbol: &str, preferred_mod: &str) -> Option<(String, *const u8)> {
    let matches = find_all_symbol_matches(symbol);
    if let Some(m) = matches
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(preferred_mod))
    {
        return Some(m.clone());
    }
    matches.into_iter().next()
}
