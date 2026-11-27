use crate::proc_select::ProcessInfo;
use std::ffi::CStr;
use std::os::windows::ffi::OsStrExt;
use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, WAIT_OBJECT_0};
use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Module32First, Module32Next, Process32First, Process32Next,
    MODULEENTRY32, PROCESSENTRY32, TH32CS_SNAPMODULE, TH32CS_SNAPMODULE32, TH32CS_SNAPPROCESS,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    VirtualAllocEx, VirtualFreeEx, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};
use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::{
    CreateRemoteThread, GetExitCodeThread, OpenProcess, WaitForSingleObject, PROCESS_CREATE_THREAD,
    PROCESS_QUERY_INFORMATION, PROCESS_VM_OPERATION, PROCESS_VM_READ, PROCESS_VM_WRITE,
};

unsafe fn get_process_ram_mb(pid: u32) -> usize {
    let h = unsafe { OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, pid) };
    if h.is_null() {
        return 0;
    }
    let mut pmc: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    let mut mb = 0;
    if (unsafe { K32GetProcessMemoryInfo(h, &mut pmc, pmc.cb) }) != 0 {
        mb = pmc.WorkingSetSize / (1024 * 1024);
    }
    unsafe {
        CloseHandle(h);
    }
    mb
}

pub unsafe fn inspect_process_modules(pid: u32, payload_name_lower: &str) -> (bool, bool) {
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid) };
    if snap == INVALID_HANDLE_VALUE || snap.is_null() {
        return (false, false);
    }

    let mut has_llama = false;
    let mut has_payload = false;
    let mut me: MODULEENTRY32 = unsafe { std::mem::zeroed() };
    me.dwSize = std::mem::size_of::<MODULEENTRY32>() as u32;

    if (unsafe { Module32First(snap, &mut me) }) != 0 {
        loop {
            let mod_name = unsafe {
                CStr::from_ptr(me.szModule.as_ptr() as *const i8)
                    .to_string_lossy()
                    .to_lowercase()
            };
            if mod_name == "llama.dll" {
                has_llama = true;
            }
            if mod_name == payload_name_lower {
                has_payload = true;
            }
            if (unsafe { Module32Next(snap, &mut me) }) == 0 {
                break;
            }
        }
    }

    unsafe {
        CloseHandle(snap);
    }
    (has_llama, has_payload)
}

pub unsafe fn find_processes_by_name(
    target_name: &str,
    payload_name_lower: &str,
) -> Vec<ProcessInfo> {
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snap == INVALID_HANDLE_VALUE || snap.is_null() {
        return Vec::new();
    }
    let mut pe: PROCESSENTRY32 = unsafe { std::mem::zeroed() };
    pe.dwSize = std::mem::size_of::<PROCESSENTRY32>() as u32;

    let target_lower = target_name.to_lowercase();
    let mut candidates = Vec::new();

    if (unsafe { Process32First(snap, &mut pe) }) != 0 {
        loop {
            let exe_name = unsafe {
                CStr::from_ptr(pe.szExeFile.as_ptr() as *const i8)
                    .to_string_lossy()
                    .to_lowercase()
            };
            if exe_name == target_lower {
                let ram_mb = unsafe { get_process_ram_mb(pe.th32ProcessID) };
                let (has_llama_lib, has_payload_lib) =
                    unsafe { inspect_process_modules(pe.th32ProcessID, payload_name_lower) };
                candidates.push(ProcessInfo {
                    pid: pe.th32ProcessID,
                    ppid: pe.th32ParentProcessID,
                    ram_mb,
                    has_llama_lib,
                    has_payload_lib,
                });
            }
            if (unsafe { Process32Next(snap, &mut pe) }) == 0 {
                break;
            }
        }
    }
    unsafe {
        CloseHandle(snap);
    }
    candidates
}

pub unsafe fn inject_library(pid: u32, clean_path: &str) -> Result<(), String> {
    let access = PROCESS_CREATE_THREAD
        | PROCESS_QUERY_INFORMATION
        | PROCESS_VM_OPERATION
        | PROCESS_VM_WRITE
        | PROCESS_VM_READ;
    let h_proc = unsafe { OpenProcess(access, 0, pid) };
    if h_proc.is_null() {
        return Err(format!(
            "OpenProcess failed for PID {} (try running terminal as Administrator)",
            pid
        ));
    }

    // Encode path as UTF-16LE with NUL terminator for LoadLibraryW
    let wide_path: Vec<u16> = std::ffi::OsStr::new(clean_path)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let byte_len = wide_path.len() * std::mem::size_of::<u16>();

    let remote_mem = unsafe {
        VirtualAllocEx(
            h_proc,
            std::ptr::null(),
            byte_len,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        )
    };
    if remote_mem.is_null() {
        unsafe { CloseHandle(h_proc) };
        return Err("VirtualAllocEx failed".to_string());
    }

    let mut written = 0usize;
    let write_ok = unsafe {
        WriteProcessMemory(
            h_proc,
            remote_mem,
            wide_path.as_ptr() as *const _,
            byte_len,
            &mut written,
        )
    };
    if write_ok == 0 || written != byte_len {
        unsafe {
            VirtualFreeEx(h_proc, remote_mem, 0, MEM_RELEASE);
            CloseHandle(h_proc);
        }
        return Err("WriteProcessMemory failed".to_string());
    }

    let k32 = unsafe { GetModuleHandleA(b"kernel32.dll\0".as_ptr()) };
    let load_lib_w = match unsafe { GetProcAddress(k32, b"LoadLibraryW\0".as_ptr()) } {
        Some(f) => f,
        None => {
            unsafe {
                VirtualFreeEx(h_proc, remote_mem, 0, MEM_RELEASE);
                CloseHandle(h_proc);
            }
            return Err("Could not resolve kernel32!LoadLibraryW".to_string());
        }
    };

    let h_thread = unsafe {
        CreateRemoteThread(
            h_proc,
            std::ptr::null(),
            0,
            Some(std::mem::transmute(load_lib_w)),
            remote_mem,
            0,
            std::ptr::null_mut(),
        )
    };
    if h_thread.is_null() {
        unsafe {
            VirtualFreeEx(h_proc, remote_mem, 0, MEM_RELEASE);
            CloseHandle(h_proc);
        }
        return Err("CreateRemoteThread failed".to_string());
    }

    let wait_res = unsafe { WaitForSingleObject(h_thread, 10_000) };
    let mut exit_code: u32 = 0;
    let got_exit = unsafe { GetExitCodeThread(h_thread, &mut exit_code) };

    unsafe {
        VirtualFreeEx(h_proc, remote_mem, 0, MEM_RELEASE);
        CloseHandle(h_thread);
        CloseHandle(h_proc);
    }

    if wait_res != WAIT_OBJECT_0 {
        return Err(format!(
            "Timed out waiting for remote LoadLibraryW thread (wait=0x{:x})",
            wait_res
        ));
    }

    if got_exit == 0 || exit_code == 0 {
        return Err(format!(
            "Remote LoadLibraryW returned NULL in PID {}! Check DLL path and runtime dependencies.",
            pid
        ));
    }

    Ok(())
}

pub fn launch_with_preload(
    _clean_path: &str,
    _senses_dir: Option<&str>,
    _explicit_host: Option<&str>,
    _explicit_port: Option<u16>,
    _cmd: &[String],
) -> ! {
    eprintln!("[!] --launch (LD_PRELOAD mode) is only supported on Linux.");
    eprintln!("    On Windows, start llama-server.exe first and then run sensory_injector.");
    std::process::exit(1);
}
