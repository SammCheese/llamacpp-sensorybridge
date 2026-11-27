use crate::proc_select::{
    find_lib_base_in_maps, parse_auxv_entry, parse_maps_line, parse_proc_maps_modules,
    parse_proc_status, ProcessInfo,
};
use std::fs;
use std::os::unix::process::CommandExt;
use std::process::Command;

pub unsafe fn inspect_process_modules(pid: u32, payload_name_lower: &str) -> (bool, bool) {
    let Ok(maps) = fs::read_to_string(format!("/proc/{}/maps", pid)) else {
        return (false, false);
    };
    parse_proc_maps_modules(&maps, payload_name_lower)
}

fn matches_proc_name(pid: u32, target_lower: &str) -> bool {
    if let Ok(exe) = fs::read_link(format!("/proc/{}/exe", pid)) {
        if let Some(name) = exe.file_name().and_then(|s| s.to_str()) {
            let clean = name.strip_suffix(" (deleted)").unwrap_or(name);
            if clean.eq_ignore_ascii_case(target_lower) {
                return true;
            }
        }
    }
    if let Ok(comm) = fs::read_to_string(format!("/proc/{}/comm", pid)) {
        if comm.trim().eq_ignore_ascii_case(target_lower) {
            return true;
        }
    }
    false
}

pub unsafe fn find_processes_by_name(
    target_name: &str,
    payload_name_lower: &str,
) -> Vec<ProcessInfo> {
    let target_lower = target_name.to_ascii_lowercase();
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };

    let mut candidates = Vec::new();
    for entry in entries.flatten() {
        let Some(pid_str) = entry.file_name().to_str().map(|s| s.to_string()) else {
            continue;
        };
        let Ok(pid) = pid_str.parse::<u32>() else {
            continue;
        };
        if !matches_proc_name(pid, &target_lower) {
            continue;
        }
        let (ppid, ram_mb) = fs::read_to_string(format!("/proc/{}/status", pid))
            .map(|s| parse_proc_status(&s))
            .unwrap_or((0, 0));
        let (has_llama_lib, has_payload_lib) =
            unsafe { inspect_process_modules(pid, payload_name_lower) };
        candidates.push(ProcessInfo {
            pid,
            ppid,
            ram_mb,
            has_llama_lib,
            has_payload_lib,
        });
    }
    candidates
}

#[cfg(target_arch = "x86_64")]
mod ptrace_x86_64 {
    use super::*;
    use std::ffi::{c_void, CStr};
    use std::io;

    fn set_errno(val: libc::c_int) {
        unsafe {
            *libc::__errno_location() = val;
        }
    }

    fn wait_for_stop(pid: libc::pid_t) -> Result<libc::c_int, String> {
        let mut status: libc::c_int = 0;
        loop {
            let rc = unsafe { libc::waitpid(pid, &mut status, 0) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(format!("waitpid failed: {}", err));
            }
            return Ok(status);
        }
    }

    unsafe fn ptrace_peek(pid: libc::pid_t, addr: u64) -> Result<u64, String> {
        set_errno(0);
        let word = unsafe {
            libc::ptrace(
                libc::PTRACE_PEEKDATA,
                pid,
                addr as *mut c_void,
                std::ptr::null_mut::<c_void>(),
            )
        };
        let err = io::Error::last_os_error();
        if word == -1 && err.raw_os_error().unwrap_or(0) != 0 {
            return Err(format!("PTRACE_PEEKDATA at 0x{:x} failed: {}", addr, err));
        }
        Ok(word as u64)
    }

    unsafe fn ptrace_poke(pid: libc::pid_t, addr: u64, word: u64) -> Result<(), String> {
        let rc = unsafe {
            libc::ptrace(
                libc::PTRACE_POKEDATA,
                pid,
                addr as *mut c_void,
                word as usize as *mut c_void,
            )
        };
        if rc != 0 {
            return Err(format!(
                "PTRACE_POKEDATA at 0x{:x} failed: {}",
                addr,
                io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    unsafe fn ptrace_write_bytes(pid: libc::pid_t, addr: u64, data: &[u8]) -> Result<(), String> {
        for (idx, chunk) in data.chunks(8).enumerate() {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            let word = u64::from_ne_bytes(buf);
            unsafe { ptrace_poke(pid, addr + (idx as u64) * 8, word)? };
        }
        Ok(())
    }

    unsafe fn find_remote_dlopen(pid: u32) -> Result<u64, String> {
        let local_dlopen = libc::dlopen as *const () as *const c_void;
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        let ok = unsafe { libc::dladdr(local_dlopen, &mut info) };
        if ok == 0 || info.dli_fname.is_null() || info.dli_fbase.is_null() {
            return Err("dladdr(dlopen) failed in local process".to_string());
        }

        let local_lib_path = unsafe {
            CStr::from_ptr(info.dli_fname)
                .to_string_lossy()
                .into_owned()
        };

        let self_maps = fs::read_to_string("/proc/self/maps")
            .map_err(|e| format!("Failed to read /proc/self/maps: {}", e))?;
        let local_base =
            find_lib_base_in_maps(&self_maps, &local_lib_path).unwrap_or(info.dli_fbase as u64);

        let dlopen_offset = (local_dlopen as u64)
            .checked_sub(local_base)
            .ok_or_else(|| "Invalid dlopen offset relative to library base".to_string())?;

        let remote_maps = fs::read_to_string(format!("/proc/{}/maps", pid))
            .map_err(|e| format!("Failed to read /proc/{}/maps: {}", pid, e))?;
        let remote_base = find_lib_base_in_maps(&remote_maps, &local_lib_path).ok_or_else(|| {
            format!(
                "Could not locate '{}' in /proc/{}/maps (target may be statically linked)",
                local_lib_path, pid
            )
        })?;

        Ok(remote_base + dlopen_offset)
    }

    fn find_trampoline_addr(pid: u32) -> Result<u64, String> {
        if let Ok(auxv) = fs::read(format!("/proc/{}/auxv", pid)) {
            if let Some(entry) = parse_auxv_entry(&auxv) {
                return Ok(entry);
            }
        }

        let exe_path = fs::read_link(format!("/proc/{}/exe", pid))
            .ok()
            .map(|p| p.to_string_lossy().into_owned());
        let maps = fs::read_to_string(format!("/proc/{}/maps", pid))
            .map_err(|e| format!("Failed to read /proc/{}/maps: {}", pid, e))?;
        for line in maps.lines() {
            let Some((start, perms, _, path)) = parse_maps_line(line) else {
                continue;
            };
            if !perms.contains('x') {
                continue;
            }
            if let Some(ref exe) = exe_path {
                let clean = path.strip_suffix(" (deleted)").unwrap_or(path).trim();
                if clean == exe {
                    return Ok(start);
                }
            }
        }
        Err(format!(
            "Could not find executable entry address for PID {}",
            pid
        ))
    }

    pub unsafe fn inject(pid: u32, clean_path: &str) -> Result<(), String> {
        let remote_dlopen = unsafe { find_remote_dlopen(pid)? };
        let trampoline_addr = find_trampoline_addr(pid)?;
        let pid_t = pid as libc::pid_t;

        let attach_rc = unsafe {
            libc::ptrace(
                libc::PTRACE_ATTACH,
                pid_t,
                std::ptr::null_mut::<c_void>(),
                std::ptr::null_mut::<c_void>(),
            )
        };
        if attach_rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EPERM) {
                return Err(format!(
                    "PTRACE_ATTACH failed with EPERM for PID {}.\n\
                     Try one of:\n\
                     1) Launch with zero-root LD_PRELOAD: sensory_injector --launch -- llama-server ...\n\
                     2) Temporarily relax Yama: sudo sysctl -w kernel.yama.ptrace_scope=0\n\
                     3) Run with sudo: sudo sensory_injector {}",
                    pid, pid
                ));
            }
            return Err(format!("PTRACE_ATTACH failed for PID {}: {}", pid, err));
        }

        let status = match wait_for_stop(pid_t) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    libc::ptrace(
                        libc::PTRACE_DETACH,
                        pid_t,
                        std::ptr::null_mut::<c_void>(),
                        std::ptr::null_mut::<c_void>(),
                    );
                }
                return Err(e);
            }
        };
        if !libc::WIFSTOPPED(status) {
            unsafe {
                libc::ptrace(
                    libc::PTRACE_DETACH,
                    pid_t,
                    std::ptr::null_mut::<c_void>(),
                    std::ptr::null_mut::<c_void>(),
                );
            }
            return Err("Target process did not stop after PTRACE_ATTACH".to_string());
        }

        let mut orig_regs: libc::user_regs_struct = unsafe { std::mem::zeroed() };
        if unsafe {
            libc::ptrace(
                libc::PTRACE_GETREGS,
                pid_t,
                std::ptr::null_mut::<c_void>(),
                &mut orig_regs as *mut libc::user_regs_struct as *mut c_void,
            )
        } != 0
        {
            let err = io::Error::last_os_error();
            unsafe {
                libc::ptrace(
                    libc::PTRACE_DETACH,
                    pid_t,
                    std::ptr::null_mut::<c_void>(),
                    std::ptr::null_mut::<c_void>(),
                );
            }
            return Err(format!("PTRACE_GETREGS failed: {}", err));
        }

        let orig_word = match unsafe { ptrace_peek(pid_t, trampoline_addr) } {
            Ok(w) => w,
            Err(e) => {
                unsafe {
                    libc::ptrace(
                        libc::PTRACE_DETACH,
                        pid_t,
                        std::ptr::null_mut::<c_void>(),
                        std::ptr::null_mut::<c_void>(),
                    );
                }
                return Err(e);
            }
        };

        // Place NUL-terminated .so path below the 128-byte System V AMD64 red zone
        let mut path_bytes = clean_path.as_bytes().to_vec();
        path_bytes.push(0);
        let padded_len = (path_bytes.len() + 7) & !7;
        let path_addr = (orig_regs.rsp - 256 - padded_len as u64) & !0xF;
        // Ensure rsp % 16 == 0 right before `call rax` (callee sees rsp % 16 == 8)
        let new_rsp = (path_addr - 16) & !0xF;

        // Patch 3-byte trampoline at AT_ENTRY: `call rax; int3` (FF D0 CC)
        let mut patched_bytes = orig_word.to_ne_bytes();
        patched_bytes[0] = 0xFF;
        patched_bytes[1] = 0xD0;
        patched_bytes[2] = 0xCC;
        let patched_word = u64::from_ne_bytes(patched_bytes);

        let run_result: Result<u64, String> = (|| {
            unsafe { ptrace_write_bytes(pid_t, path_addr, &path_bytes)? };
            unsafe { ptrace_poke(pid_t, trampoline_addr, patched_word)? };

            let mut call_regs = orig_regs;
            call_regs.rip = trampoline_addr;
            call_regs.rsp = new_rsp;
            call_regs.rax = remote_dlopen;
            call_regs.rdi = path_addr;
            call_regs.rsi = (libc::RTLD_NOW | libc::RTLD_LOCAL) as u64;
            // Prevent Linux kernel syscall-restart from subtracting 2 from rip
            call_regs.orig_rax = (-1i64) as u64;

            if unsafe {
                libc::ptrace(
                    libc::PTRACE_SETREGS,
                    pid_t,
                    std::ptr::null_mut::<c_void>(),
                    &call_regs as *const libc::user_regs_struct as *mut c_void,
                )
            } != 0
            {
                return Err(format!(
                    "PTRACE_SETREGS (call) failed: {}",
                    io::Error::last_os_error()
                ));
            }

            if unsafe {
                libc::ptrace(
                    libc::PTRACE_CONT,
                    pid_t,
                    std::ptr::null_mut::<c_void>(),
                    std::ptr::null_mut::<c_void>(),
                )
            } != 0
            {
                return Err(format!(
                    "PTRACE_CONT failed: {}",
                    io::Error::last_os_error()
                ));
            }

            loop {
                let st = wait_for_stop(pid_t)?;
                if libc::WIFSTOPPED(st) {
                    let sig = libc::WSTOPSIG(st);
                    if sig == libc::SIGTRAP {
                        let mut res_regs: libc::user_regs_struct = unsafe { std::mem::zeroed() };
                        if unsafe {
                            libc::ptrace(
                                libc::PTRACE_GETREGS,
                                pid_t,
                                std::ptr::null_mut::<c_void>(),
                                &mut res_regs as *mut libc::user_regs_struct as *mut c_void,
                            )
                        } != 0
                        {
                            return Err(format!(
                                "PTRACE_GETREGS (result) failed: {}",
                                io::Error::last_os_error()
                            ));
                        }
                        return Ok(res_regs.rax);
                    }
                    if sig == libc::SIGSEGV
                        || sig == libc::SIGILL
                        || sig == libc::SIGBUS
                        || sig == libc::SIGABRT
                    {
                        return Err(format!(
                            "Remote dlopen crashed with signal {} (restoring target state)",
                            sig
                        ));
                    }
                    let _ = unsafe {
                        libc::ptrace(
                            libc::PTRACE_CONT,
                            pid_t,
                            std::ptr::null_mut::<c_void>(),
                            sig as usize as *mut c_void,
                        )
                    };
                } else if libc::WIFEXITED(st) || libc::WIFSIGNALED(st) {
                    return Err("Target process terminated during injection".to_string());
                }
            }
        })();

        // Always restore original code, registers, and detach cleanly
        let _ = unsafe { ptrace_poke(pid_t, trampoline_addr, orig_word) };
        let _ = unsafe {
            libc::ptrace(
                libc::PTRACE_SETREGS,
                pid_t,
                std::ptr::null_mut::<c_void>(),
                &orig_regs as *const libc::user_regs_struct as *mut c_void,
            )
        };
        let _ = unsafe {
            libc::ptrace(
                libc::PTRACE_DETACH,
                pid_t,
                std::ptr::null_mut::<c_void>(),
                std::ptr::null_mut::<c_void>(),
            )
        };

        let dlopen_handle = run_result?;
        if dlopen_handle == 0 {
            return Err(format!(
                "Remote dlopen(\"{}\") returned NULL in PID {}! Check library path and `ldd` dependencies.",
                clean_path, pid
            ));
        }
        Ok(())
    }
}

pub unsafe fn inject_library(pid: u32, clean_path: &str) -> Result<(), String> {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { ptrace_x86_64::inject(pid, clean_path) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (pid, clean_path);
        Err(
            "Runtime ptrace injection is currently implemented for Linux x86_64 only.\n\
             On this architecture, use zero-root LD_PRELOAD launch mode instead:\n\
             sensory_injector --launch [--senses-dir <dir>] -- llama-server <args...>"
                .to_string(),
        )
    }
}

pub fn launch_with_preload(
    clean_path: &str,
    senses_dir: Option<&str>,
    explicit_host: Option<&str>,
    explicit_port: Option<u16>,
    cmd: &[String],
) -> ! {
    if cmd.is_empty() {
        eprintln!("[!] Missing command after --launch (expected: sensory_injector --launch -- llama-server ...)");
        std::process::exit(1);
    }

    let ld_preload = match std::env::var("LD_PRELOAD") {
        Ok(existing) if !existing.trim().is_empty() => format!("{}:{}", clean_path, existing),
        _ => clean_path.to_string(),
    };

    let mut command = Command::new(&cmd[0]);
    if cmd.len() > 1 {
        command.args(&cmd[1..]);
    }
    command.env("LD_PRELOAD", &ld_preload);

    if let Some(dir) = senses_dir {
        let abs_dir = match fs::canonicalize(dir) {
            Ok(p) => p.to_string_lossy().into_owned(),
            Err(_) => {
                eprintln!("[!] Senses directory not found: '{}'", dir);
                std::process::exit(1);
            }
        };
        println!("[*] Setting SENSORY_SENSES_DIR={}", abs_dir);
        command.env("SENSORY_SENSES_DIR", abs_dir);
    }

    if let Some(host) = explicit_host {
        println!("[*] Setting SENSORY_HOST={}", host);
        command.env("SENSORY_HOST", host);
    }

    if let Some(port) = explicit_port {
        command.env("SENSORY_PORT", port.to_string());
    }

    println!("[*] Launching '{}' with LD_PRELOAD={}", cmd[0], ld_preload);
    let err = command.exec();
    eprintln!("[!] Failed to exec '{}': {}", cmd[0], err);
    std::process::exit(1);
}
