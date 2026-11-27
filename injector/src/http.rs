use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

pub fn json_escape(s: &str) -> String {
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

pub fn http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Option<(u16, String)> {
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

pub fn wait_for_bridge_port(pid: u32, base_port: u16, timeout: Duration) -> Option<u16> {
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

pub fn auto_load_senses_dir(pid: u32, base_port: u16, dir: &str) {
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
        Some((status, resp)) if (200..300).contains(&status) => {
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

pub fn rebind_bridge_host(pid: u32, base_port: u16, host: &str) -> u16 {
    let Some(port) = wait_for_bridge_port(pid, base_port, Duration::from_secs(5)) else {
        eprintln!(
            "[!] Timed out locating SensoryBridge HTTP API for PID {} on ports {}..{}",
            pid,
            base_port,
            base_port.saturating_add(16)
        );
        std::process::exit(1);
    };

    let body = format!("{{\"host\":\"{}\"}}", json_escape(host));
    match http_request(port, "POST", "/rebind", Some(&body)) {
        Some((status, resp)) if (200..300).contains(&status) => {
            let display_addr = match host.parse::<IpAddr>() {
                Ok(ip) => SocketAddr::new(ip, port).to_string(),
                Err(_) => format!("{}:{}", host, port),
            };
            println!(
                "[+] Rebound SensoryBridge REST API to http://{}",
                display_addr
            );
            println!("    {}", resp);
            port
        }
        Some((status, resp)) => {
            eprintln!("[!] POST /rebind failed (HTTP {}): {}", status, resp);
            std::process::exit(1);
        }
        None => {
            eprintln!(
                "[!] Failed to send POST /rebind to http://127.0.0.1:{}",
                port
            );
            std::process::exit(1);
        }
    }
}
