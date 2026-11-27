#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::*;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::*;

#[cfg(windows)]
pub const DEFAULT_TARGET_EXE: &str = "llama-server.exe";
#[cfg(not(windows))]
pub const DEFAULT_TARGET_EXE: &str = "llama-server";

#[cfg(windows)]
pub const DEFAULT_PAYLOAD_LIB: &str = "sensory_payload.dll";
#[cfg(not(windows))]
pub const DEFAULT_PAYLOAD_LIB: &str = "libsensory_payload.so";

#[cfg(windows)]
pub const LLAMA_LIB_LABEL: &str = "llama.dll";
#[cfg(not(windows))]
pub const LLAMA_LIB_LABEL: &str = "libllama.so";
