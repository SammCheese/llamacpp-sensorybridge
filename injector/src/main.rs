use std::env;
use std::ffi::CStr;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::time::{Duration, Instant};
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

struct ProcessInfo {
    pid: u32,
    ppid: u32,
    ram_mb: usize,
    has_llama_dll: bool,
    has_payload_dll: bool,
}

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

unsafe fn inspect_process_modules(pid: u32, payload_name_lower: &str) -> (bool, bool) {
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

unsafe fn find_processes_by_name(target_name: &str, payload_name_lower: &str) -> Vec<ProcessInfo> {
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
                let (has_llama_dll, has_payload_dll) =
                    unsafe { inspect_process_modules(pe.th32ProcessID, payload_name_lower) };
                candidates.push(ProcessInfo {
                    pid: pe.th32ProcessID,
                    ppid: pe.th32ParentProcessID,
                    ram_mb,
                    has_llama_dll,
                    has_payload_dll,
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

fn select_worker(mut candidates: Vec<ProcessInfo>, target_name: &str) -> Option<ProcessInfo> {
    if candidates.is_empty() {
        return None;
    }

    let all_pids: Vec<u32> = candidates.iter().map(|c| c.pid).collect();
    println!("[*] Found {} '{}' process(es):", candidates.len(), target_name);
    for c in &candidates {
        let role = if all_pids.contains(&c.ppid) {
            "worker"
        } else if candidates.len() > 1 {
            "router?"
        } else {
            "single"
        };
        println!(
            "    -> PID: {:<6} | Parent: {:<6} | Role: {:<7} | RAM: {:>5} MB | llama.dll: {:<3} | injected: {}",
            c.pid,
            c.ppid,
            role,
            c.ram_mb,
            if c.has_llama_dll { "yes" } else { "no" },
            if c.has_payload_dll { "yes" } else { "no" },
        );
    }

    // Prefer child worker processes with llama.dll loaded (and not yet injected), then largest RAM.
    candidates.sort_by_key(|c| {
        let is_child_worker = all_pids.contains(&c.ppid);
        (
            is_child_worker,
            c.has_llama_dll,
            !c.has_payload_dll,
            c.ram_mb,
            c.pid,
        )
    });

    let best = candidates.pop().unwrap();
    if all_pids.len() > 1 {
        println!(
            "[+] Router Mode detected! Selecting Worker PID {} ({} MB RAM)",
            best.pid, best.ram_mb
        );
    }
    Some(best)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn http_request(port: u16, method: &str, path: &str, body: Option<&str>) -> Option<(u16, String)> {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(250)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            method, path, port, payload.len(), payload
        )
    } else {
        format!(
            "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            method, path, port
        )
    };

    stream.write_all(req.as_bytes()).ok()?;
    let mut raw = String::new();
    let _ = stream.read_to_string(&mut raw);

    let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    Some((status, resp_body.to_string()))
}

fn wait_for_bridge_port(pid: u32, base_port: u16, timeout: Duration) -> Option<u16> {
    let needle = format!("\"worker_pid\":{}", pid);
    let needle_sp = format!("\"worker_pid\": {}", pid);
    let deadline = Instant::now() + timeout;

    while Instant::now() < deadline {
        for offset in 0..16u16 {
            let port = base_port.saturating_add(offset);
            if let Some((200, body)) = http_request(port, "GET", "/status", None) {
                if body.contains(&needle) || body.contains(&needle_sp) {
                    return Some(port);
                }
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    None
}

fn auto_load_senses_dir(pid: u32, base_port: u16, dir: &str) {
    let abs_dir = match std::fs::canonicalize(dir) {
        Ok(p) => p.to_string_lossy().replace(r"\\?\", ""),
        Err(_) => {
            eprintln!("[!] Senses directory not found: '{}'", dir);
            std::process::exit(1);
        }
    };

    println!(
        "[*] Waiting for SensoryBridge HTTP API on PID {} to auto-load '{}' ...",
        pid, abs_dir
    );
    let Some(port) = wait_for_bridge_port(pid, base_port, Duration::from_secs(5)) else {
        eprintln!(
            "[!] Timed out locating SensoryBridge HTTP API for PID {} on ports {}..{}",
            pid,
            base_port,
            base_port.saturating_add(16)
        );
        std::process::exit(1);
    };

    let body = format!("{{\"dir\":\"{}\"}}", json_escape(&abs_dir));
    match http_request(port, "POST", "/load-dir", Some(&body)) {
        Some((status, resp)) if status >= 200 && status < 300 => {
            println!("[+] Auto-loaded senses via http://127.0.0.1:{}/load-dir", port);
            println!("    {}", resp);
        }
        Some((status, resp)) => {
            eprintln!("[!] POST /load-dir failed (HTTP {}): {}", status, resp);
            std::process::exit(1);
        }
        None => {
            eprintln!("[!] Failed to send POST /load-dir to http://127.0.0.1:{}", port);
            std::process::exit(1);
        }
    }
}

fn print_usage() {
    println!("Usage:");
    println!("  sensory_injector [target_exe_or_pid] [dll_path] [--senses-dir <folder>] [--port <base_port>]");
    println!("  sensory_injector --list [target_exe]");
    println!();
    println!("Options:");
    println!("  --senses-dir, -d <dir>   Auto-load all *.gguf cvecs in <dir> (with il_start/il_end from JSON/GGUF)");
    println!("  --port <u16>             Base HTTP port to probe (default: SENSORY_PORT or 7777)");
    println!("  --list                   List router & worker processes without injecting");
    println!();
    println!("Examples:");
    println!("  sensory_injector --senses-dir .\\sensory_vectors");
    println!("  sensory_injector 12345 --senses-dir C:\\Sensory\\sensory_vectors");
    println!("  sensory_injector --list llama-server.exe");
}

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();

    let mut list_only = false;
    let mut senses_dir: Option<String> = None;
    let mut base_port: u16 = env::var("SENSORY_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(7777);
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "--list" => {
                list_only = true;
            }
            "--senses-dir" | "--load-dir" | "--dir" | "-d" => {
                i += 1;
                if i >= raw_args.len() {
                    eprintln!("[!] Missing folder path after {}", raw_args[i - 1]);
                    std::process::exit(1);
                }
                senses_dir = Some(raw_args[i].clone());
            }
            "--port" => {
                i += 1;
                if i >= raw_args.len() {
                    eprintln!("[!] Missing port number after --port");
                    std::process::exit(1);
                }
                base_port = raw_args[i].parse::<u16>().unwrap_or_else(|_| {
                    eprintln!("[!] Invalid port: '{}'", raw_args[i]);
                    std::process::exit(1);
                });
            }
            other => {
                if let Some(val) = other.strip_prefix("--senses-dir=") {
                    senses_dir = Some(val.to_string());
                } else if let Some(val) = other.strip_prefix("--load-dir=") {
                    senses_dir = Some(val.to_string());
                } else {
                    positional.push(other.to_string());
                }
            }
        }
        i += 1;
    }

    let target = positional
        .first()
        .map(|s| s.as_str())
        .unwrap_or("llama-server.exe");

    let dll_path: PathBuf = if !list_only && positional.len() >= 2 {
        PathBuf::from(&positional[1])
    } else {
        env::current_exe()
            .expect("Failed to determine current executable path")
            .parent()
            .expect("Executable has no parent directory")
            .join("sensory_payload.dll")
    };

    let payload_name_lower = dll_path
        .file_name()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_else(|| "sensory_payload.dll".to_string());

    if list_only {
        let procs = unsafe { find_processes_by_name(target, &payload_name_lower) };
        if procs.is_empty() {
            eprintln!("[!] No '{}' processes found.", target);
            std::process::exit(1);
        }
        let _ = select_worker(procs, target);
        return;
    }

    let abs_dll = std::fs::canonicalize(&dll_path).unwrap_or_else(|_| {
        eprintln!("[!] Could not find DLL at {:?}", dll_path);
        std::process::exit(1);
    });

    // Strip Windows `\\?\` verbatim prefix for LoadLibraryW compatibility
    let clean_path = abs_dll.to_string_lossy().replace(r"\\?\", "");

    let pid = match target.parse::<u32>() {
        Ok(id) => id,
        Err(_) => {
            let procs = unsafe { find_processes_by_name(target, &payload_name_lower) };
            match select_worker(procs, target) {
                Some(info) => info.pid,
                None => {
                    eprintln!(
                        "[!] Process '{}' not found. Make sure llama-server.exe is running and a model is loaded!",
                        target
                    );
                    std::process::exit(1);
                }
            }
        }
    };

    let (_, already_loaded) = unsafe { inspect_process_modules(pid, &payload_name_lower) };
    if already_loaded {
        println!(
            "[*] '{}' is already loaded in PID {}.",
            payload_name_lower, pid
        );
        if let Some(ref dir) = senses_dir {
            auto_load_senses_dir(pid, base_port, dir);
        } else {
            println!("    Skipping duplicate injection (restart worker to reload a rebuilt DLL).");
        }
        return;
    }

    println!("[*] Attaching to PID {} and injecting {} ...", pid, clean_path);

    let access = PROCESS_CREATE_THREAD
        | PROCESS_QUERY_INFORMATION
        | PROCESS_VM_OPERATION
        | PROCESS_VM_WRITE
        | PROCESS_VM_READ;
    let h_proc = unsafe { OpenProcess(access, 0, pid) };
    if h_proc.is_null() {
        eprintln!(
            "[!] OpenProcess failed for PID {} (try running terminal as Administrator)",
            pid
        );
        std::process::exit(1);
    }

    // Encode path as UTF-16LE with NUL terminator for LoadLibraryW
    let wide_path: Vec<u16> = std::ffi::OsStr::new(&clean_path)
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
        eprintln!("[!] VirtualAllocEx failed");
        unsafe { CloseHandle(h_proc) };
        std::process::exit(1);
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
        eprintln!("[!] WriteProcessMemory failed");
        unsafe {
            VirtualFreeEx(h_proc, remote_mem, 0, MEM_RELEASE);
            CloseHandle(h_proc);
        }
        std::process::exit(1);
    }

    let k32 = unsafe { GetModuleHandleA(b"kernel32.dll\0".as_ptr()) };
    let load_lib_w = match unsafe { GetProcAddress(k32, b"LoadLibraryW\0".as_ptr()) } {
        Some(f) => f,
        None => {
            eprintln!("[!] Could not resolve kernel32!LoadLibraryW");
            unsafe {
                VirtualFreeEx(h_proc, remote_mem, 0, MEM_RELEASE);
                CloseHandle(h_proc);
            }
            std::process::exit(1);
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
        eprintln!("[!] CreateRemoteThread failed");
        unsafe {
            VirtualFreeEx(h_proc, remote_mem, 0, MEM_RELEASE);
            CloseHandle(h_proc);
        }
        std::process::exit(1);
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
        eprintln!(
            "[!] Timed out waiting for remote LoadLibraryW thread (wait=0x{:x})",
            wait_res
        );
        std::process::exit(1);
    }

    if got_exit == 0 || exit_code == 0 {
        eprintln!(
            "[!] Remote LoadLibraryW returned NULL in PID {}! Check DLL path and runtime dependencies.",
            pid
        );
        std::process::exit(1);
    }

    println!("[+] Successfully attached to Worker PID {}!", pid);

    if let Some(ref dir) = senses_dir {
        auto_load_senses_dir(pid, base_port, dir);
    } else if let Some(port) = wait_for_bridge_port(pid, base_port, Duration::from_secs(3)) {
        println!("[+] SensoryBridge REST API is live at http://127.0.0.1:{}", port);
    } else {
        println!("[+] Check worker console for bound HTTP port (default http://127.0.0.1:{}).", base_port);
    }
}
