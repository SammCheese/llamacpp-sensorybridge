use crate::platform::LLAMA_LIB_LABEL;

pub struct ProcessInfo {
    pub pid: u32,
    pub ppid: u32,
    pub ram_mb: usize,
    pub has_llama_lib: bool,
    pub has_payload_lib: bool,
}

pub fn select_worker(mut candidates: Vec<ProcessInfo>, target_name: &str) -> Option<ProcessInfo> {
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
            "    -> PID: {:<6} | Parent: {:<6} | Role: {:<7} | RAM: {:>5} MB | {}: {:<3} | injected: {}",
            c.pid,
            c.ppid,
            role,
            c.ram_mb,
            LLAMA_LIB_LABEL,
            if c.has_llama_lib { "yes" } else { "no" },
            if c.has_payload_lib { "yes" } else { "no" },
        );
    }

    // Prefer child worker processes with libllama/llama.dll loaded (and not yet injected), then largest RAM.
    candidates.sort_by_key(|c| {
        let is_child_worker = all_pids.contains(&c.ppid);
        (
            is_child_worker,
            c.has_llama_lib,
            !c.has_payload_lib,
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

// ---------------------------------------------------------------------------
// Cross-platform /proc parsers (compiled on all OSes so tests run everywhere)
// ---------------------------------------------------------------------------

#[cfg_attr(windows, allow(dead_code))]
pub fn parse_proc_status(content: &str) -> (u32, usize) {
    let mut ppid = 0u32;
    let mut ram_mb = 0usize;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("PPid:") {
            if let Ok(v) = rest.trim().parse::<u32>() {
                ppid = v;
            }
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<usize>() {
                    ram_mb = kb / 1024;
                }
            }
        }
    }
    (ppid, ram_mb)
}

#[cfg_attr(windows, allow(dead_code))]
pub fn parse_maps_line(line: &str) -> Option<(u64, &str, u64, &str)> {
    let mut rest = line.trim_start();
    let mut next_field = || -> Option<&str> {
        let idx = rest.find(char::is_whitespace)?;
        let field = &rest[..idx];
        rest = rest[idx..].trim_start();
        Some(field)
    };
    let addr_range = next_field()?;
    let perms = next_field()?;
    let offset_hex = next_field()?;
    let _dev = next_field()?;
    let (_inode, path) = match rest.find(char::is_whitespace) {
        Some(idx) => (&rest[..idx], rest[idx..].trim_start()),
        None => (rest, ""),
    };
    let start_hex = addr_range.split('-').next()?;
    let start = u64::from_str_radix(start_hex, 16).ok()?;
    let offset = u64::from_str_radix(offset_hex, 16).ok()?;
    Some((start, perms, offset, path))
}

#[cfg_attr(windows, allow(dead_code))]
fn clean_maps_basename_lower(path: &str) -> String {
    let trimmed = path.strip_suffix(" (deleted)").unwrap_or(path).trim();
    let base = trimmed.rsplit('/').next().unwrap_or(trimmed);
    base.to_ascii_lowercase()
}

#[cfg_attr(windows, allow(dead_code))]
pub fn parse_proc_maps_modules(content: &str, payload_name_lower: &str) -> (bool, bool) {
    let mut has_llama = false;
    let mut has_payload = false;
    let payload_dot = format!("{}.", payload_name_lower);

    for line in content.lines() {
        let Some((_, _, _, path)) = parse_maps_line(line) else {
            continue;
        };
        if path.is_empty() || path.starts_with('[') {
            continue;
        }
        let base = clean_maps_basename_lower(path);
        if base == "libllama.so" || base.starts_with("libllama.so.") {
            has_llama = true;
        }
        if base == payload_name_lower || base.starts_with(&payload_dot) {
            has_payload = true;
        }
    }
    (has_llama, has_payload)
}

#[cfg_attr(windows, allow(dead_code))]
pub fn find_lib_base_in_maps(content: &str, target_path: &str) -> Option<u64> {
    let target_clean = target_path.strip_suffix(" (deleted)").unwrap_or(target_path);
    let target_base = clean_maps_basename_lower(target_clean);

    let mut exact_zero: Option<u64> = None;
    let mut exact_any: Option<u64> = None;
    let mut base_zero: Option<u64> = None;
    let mut base_any: Option<u64> = None;

    for line in content.lines() {
        let Some((start, _, offset, path)) = parse_maps_line(line) else {
            continue;
        };
        if path.is_empty() || path.starts_with('[') {
            continue;
        }
        let clean = path.strip_suffix(" (deleted)").unwrap_or(path).trim();
        if clean == target_clean {
            exact_any = Some(exact_any.map_or(start, |cur| cur.min(start)));
            if offset == 0 {
                exact_zero = Some(exact_zero.map_or(start, |cur| cur.min(start)));
            }
        }
        if clean_maps_basename_lower(clean) == target_base {
            base_any = Some(base_any.map_or(start, |cur| cur.min(start)));
            if offset == 0 {
                base_zero = Some(base_zero.map_or(start, |cur| cur.min(start)));
            }
        }
    }

    exact_zero.or(base_zero).or(exact_any).or(base_any)
}

#[cfg_attr(windows, allow(dead_code))]
pub fn parse_auxv_entry(bytes: &[u8]) -> Option<u64> {
    const AT_NULL: u64 = 0;
    const AT_ENTRY: u64 = 9;

    for chunk in bytes.chunks_exact(16) {
        let key = u64::from_ne_bytes(chunk[0..8].try_into().ok()?);
        let val = u64::from_ne_bytes(chunk[8..16].try_into().ok()?);
        if key == AT_NULL {
            break;
        }
        if key == AT_ENTRY && val != 0 {
            return Some(val);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_linux_proc_status() {
        let status = "\
Name:\tllama-server
Umask:\t0022
State:\tS (sleeping)
Pid:\t4242
PPid:\t1337
VmPeak:\t12345678 kB
VmRSS:\t2097152 kB
Threads:\t16
";
        assert_eq!(parse_proc_status(status), (1337, 2048));
    }

    #[test]
    fn parses_linux_proc_maps_and_bases() {
        let maps = "\
55e100000000-55e100020000 r--p 00000000 08:01 100 /opt/llama.cpp/build/bin/llama-server
55e100020000-55e100100000 r-xp 00020000 08:01 100 /opt/llama.cpp/build/bin/llama-server
7f1000000000-7f1000028000 r--p 00000000 08:01 200 /usr/lib/x86_64-linux-gnu/libc.so.6
7f1000028000-7f10001b0000 r-xp 00028000 08:01 200 /usr/lib/x86_64-linux-gnu/libc.so.6
7f2000000000-7f2000400000 r-xp 00000000 08:01 300 /opt/my dir/libllama.so.0
7f3000000000-7f3000050000 r-xp 00000000 08:01 400 /tmp/libsensory_payload.so (deleted)
7fff00000000-7fff00021000 rw-p 00000000 00:00 0   [stack]
";
        assert_eq!(
            parse_proc_maps_modules(maps, "libsensory_payload.so"),
            (true, true)
        );
        assert_eq!(
            find_lib_base_in_maps(maps, "/usr/lib/x86_64-linux-gnu/libc.so.6"),
            Some(0x7f10_0000_0000)
        );
        assert_eq!(
            find_lib_base_in_maps(maps, "/lib64/libc.so.6"),
            Some(0x7f10_0000_0000)
        );
    }

    #[test]
    fn parses_linux_auxv_at_entry() {
        let mut auxv = Vec::new();
        auxv.extend_from_slice(&3u64.to_ne_bytes()); // AT_PHDR
        auxv.extend_from_slice(&0x400040u64.to_ne_bytes());
        auxv.extend_from_slice(&9u64.to_ne_bytes()); // AT_ENTRY
        auxv.extend_from_slice(&0x55e1_0002_1234u64.to_ne_bytes());
        auxv.extend_from_slice(&0u64.to_ne_bytes()); // AT_NULL
        auxv.extend_from_slice(&0u64.to_ne_bytes());
        assert_eq!(parse_auxv_entry(&auxv), Some(0x55e1_0002_1234));
    }
}
