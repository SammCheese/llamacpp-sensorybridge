mod http;
mod platform;
mod proc_select;

use http::{auto_load_senses_dir, rebind_bridge_host, wait_for_bridge_port};
use platform::{DEFAULT_PAYLOAD_LIB, DEFAULT_TARGET_EXE};
use proc_select::select_worker;
use std::env;
use std::net::IpAddr;
use std::path::PathBuf;
use std::time::Duration;

fn parse_host_value(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("all") || trimmed == "*" {
        return Some("0.0.0.0".to_string());
    }
    if trimmed.eq_ignore_ascii_case("localhost") {
        return Some("127.0.0.1".to_string());
    }
    trimmed.parse::<IpAddr>().ok().map(|ip| ip.to_string())
}

fn print_usage() {
    println!("Usage:");
    println!("  sensory_injector [target_exe_or_pid] [payload_lib_path] [--senses-dir <folder>] [--host [ip]] [--port <base_port>]");
    println!("  sensory_injector --list [target_exe]");
    #[cfg(target_os = "linux")]
    println!("  sensory_injector --launch [--senses-dir <folder>] [--host [ip]] [--port <u16>] [--payload <so_path>] -- <cmd> [args...]");
    println!();
    println!("Options:");
    println!("  --senses-dir, -d <dir>   Auto-load all *.gguf cvecs in <dir> (with il_start/il_end from JSON/GGUF)");
    println!("  --host [ip]              Bind HTTP API to all interfaces (0.0.0.0) or a specific IP (default: 127.0.0.1)");
    println!("  --payload <path>         Path to {} (default: next to this binary)", DEFAULT_PAYLOAD_LIB);
    println!("  --port <u16>             Base HTTP port to probe or bind (default: SENSORY_PORT or 7777)");
    println!("  --list                   List router & worker processes without injecting");
    #[cfg(target_os = "linux")]
    println!("  --launch                 Launch <cmd> with LD_PRELOAD (zero-root, works on x86_64 & aarch64)");
    println!();
    println!("Examples:");
    #[cfg(windows)]
    {
        println!("  sensory_injector --senses-dir .\\sensory_vectors");
        println!("  sensory_injector --host --senses-dir .\\sensory_vectors");
        println!("  sensory_injector 12345 --host 0.0.0.0");
        println!("  sensory_injector --list llama-server.exe");
    }
    #[cfg(not(windows))]
    {
        println!("  sensory_injector --launch --host --senses-dir ./sensory_vectors -- llama-server -m model.gguf");
        println!("  sensory_injector --host --senses-dir ./sensory_vectors");
        println!("  sensory_injector 12345 --host 0.0.0.0");
        println!("  sensory_injector --list llama-server");
    }
}

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();

    let mut list_only = false;
    let mut launch_mode = false;
    let mut senses_dir: Option<String> = None;
    let mut explicit_host: Option<String> = None;
    let mut explicit_payload: Option<PathBuf> = None;
    let mut explicit_port: Option<u16> = None;
    let mut base_port: u16 = env::var("SENSORY_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(7777);
    let mut positional: Vec<String> = Vec::new();
    let mut launch_cmd: Vec<String> = Vec::new();

    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--" {
            launch_cmd.extend_from_slice(&raw_args[i + 1..]);
            break;
        }
        match raw_args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "--list" => {
                list_only = true;
            }
            "--launch" => {
                launch_mode = true;
            }
            "--host" => {
                if let Some(next) = raw_args.get(i + 1) {
                    if let Some(parsed) = parse_host_value(next) {
                        explicit_host = Some(parsed);
                        i += 1;
                    } else {
                        explicit_host = Some("0.0.0.0".to_string());
                    }
                } else {
                    explicit_host = Some("0.0.0.0".to_string());
                }
            }
            "--payload" => {
                i += 1;
                if i >= raw_args.len() {
                    eprintln!("[!] Missing library path after --payload");
                    std::process::exit(1);
                }
                explicit_payload = Some(PathBuf::from(&raw_args[i]));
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
                let parsed = raw_args[i].parse::<u16>().unwrap_or_else(|_| {
                    eprintln!("[!] Invalid port: '{}'", raw_args[i]);
                    std::process::exit(1);
                });
                base_port = parsed;
                explicit_port = Some(parsed);
            }
            other => {
                if let Some(val) = other.strip_prefix("--senses-dir=") {
                    senses_dir = Some(val.to_string());
                } else if let Some(val) = other.strip_prefix("--load-dir=") {
                    senses_dir = Some(val.to_string());
                } else if let Some(val) = other.strip_prefix("--payload=") {
                    explicit_payload = Some(PathBuf::from(val));
                } else if let Some(val) = other.strip_prefix("--host=") {
                    let parsed = parse_host_value(val).unwrap_or_else(|| {
                        eprintln!("[!] Invalid host IP: '{}'", val);
                        std::process::exit(1);
                    });
                    explicit_host = Some(parsed);
                } else {
                    positional.push(other.to_string());
                }
            }
        }
        i += 1;
    }

    let default_payload_path = || {
        env::current_exe()
            .expect("Failed to determine current executable path")
            .parent()
            .expect("Executable has no parent directory")
            .join(DEFAULT_PAYLOAD_LIB)
    };

    if launch_mode {
        if launch_cmd.is_empty() {
            launch_cmd = positional;
        }
        let lib_path = explicit_payload.unwrap_or_else(default_payload_path);
        let abs_lib = std::fs::canonicalize(&lib_path).unwrap_or_else(|_| {
            eprintln!("[!] Could not find payload library at {:?}", lib_path);
            std::process::exit(1);
        });
        let clean_path = abs_lib.to_string_lossy().replace(r"\\?\", "");
        platform::launch_with_preload(
            &clean_path,
            senses_dir.as_deref(),
            explicit_host.as_deref(),
            explicit_port,
            &launch_cmd,
        );
    }

    let target = positional
        .first()
        .map(|s| s.as_str())
        .unwrap_or(DEFAULT_TARGET_EXE);

    let lib_path: PathBuf = if let Some(p) = explicit_payload {
        p
    } else if !list_only && positional.len() >= 2 {
        PathBuf::from(&positional[1])
    } else {
        default_payload_path()
    };

    let payload_name_lower = lib_path
        .file_name()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_else(|| DEFAULT_PAYLOAD_LIB.to_string());

    if list_only {
        let procs = unsafe { platform::find_processes_by_name(target, &payload_name_lower) };
        if procs.is_empty() {
            eprintln!("[!] No '{}' processes found.", target);
            std::process::exit(1);
        }
        let _ = select_worker(procs, target);
        return;
    }

    let abs_lib = std::fs::canonicalize(&lib_path).unwrap_or_else(|_| {
        eprintln!("[!] Could not find payload library at {:?}", lib_path);
        std::process::exit(1);
    });

    // Strip Windows `\\?\` verbatim prefix for LoadLibraryW compatibility
    let clean_path = abs_lib.to_string_lossy().replace(r"\\?\", "");

    let pid = match target.parse::<u32>() {
        Ok(id) => id,
        Err(_) => {
            let procs = unsafe { platform::find_processes_by_name(target, &payload_name_lower) };
            match select_worker(procs, target) {
                Some(info) => info.pid,
                None => {
                    eprintln!(
                        "[!] Process '{}' not found. Make sure {} is running and a model is loaded!",
                        target, DEFAULT_TARGET_EXE
                    );
                    std::process::exit(1);
                }
            }
        }
    };

    let (_, already_loaded) =
        unsafe { platform::inspect_process_modules(pid, &payload_name_lower) };
    if already_loaded {
        println!(
            "[*] '{}' is already loaded in PID {}.",
            payload_name_lower, pid
        );
        if senses_dir.is_none() && explicit_host.is_none() {
            println!("    Skipping duplicate injection (restart worker to reload a rebuilt library).");
            return;
        }
        if let Some(ref dir) = senses_dir {
            auto_load_senses_dir(pid, base_port, dir);
        }
        if let Some(ref host) = explicit_host {
            let _ = rebind_bridge_host(pid, base_port, host);
        }
        return;
    }

    println!("[*] Attaching to PID {} and injecting {} ...", pid, clean_path);

    if let Err(err) = unsafe { platform::inject_library(pid, &clean_path) } {
        eprintln!("[!] {}", err);
        std::process::exit(1);
    }

    println!("[+] Successfully attached to Worker PID {}!", pid);

    if let Some(ref dir) = senses_dir {
        auto_load_senses_dir(pid, base_port, dir);
    }
    if let Some(ref host) = explicit_host {
        let _ = rebind_bridge_host(pid, base_port, host);
    } else if senses_dir.is_none() {
        if let Some(port) = wait_for_bridge_port(pid, base_port, Duration::from_secs(3)) {
            println!("[+] SensoryBridge REST API is live at http://127.0.0.1:{}", port);
        } else {
            println!(
                "[+] Check worker console for bound HTTP port (default http://127.0.0.1:{}).",
                base_port
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_host_value;

    #[test]
    fn parses_host_flag_values() {
        assert_eq!(parse_host_value("0.0.0.0").as_deref(), Some("0.0.0.0"));
        assert_eq!(parse_host_value("all").as_deref(), Some("0.0.0.0"));
        assert_eq!(parse_host_value("*").as_deref(), Some("0.0.0.0"));
        assert_eq!(parse_host_value("localhost").as_deref(), Some("127.0.0.1"));
        assert_eq!(parse_host_value("::").as_deref(), Some("::"));
        assert_eq!(parse_host_value("12345"), None);
        assert_eq!(parse_host_value("--senses-dir"), None);
    }
}
