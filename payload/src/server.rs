use crate::engine::{default_min_strength, CvecMode, Impulse};
use crate::{API, PROBE_LAYER, STATE};
use once_cell::sync::Lazy;
use serde::Deserialize;
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Mutex};
use tiny_http::{Header, Method, Response, Server, StatusCode};

static SSE_CLIENTS: Lazy<Mutex<Vec<mpsc::SyncSender<String>>>> =
    Lazy::new(|| Mutex::new(Vec::new()));

pub fn broadcast_sse(json_payload: &str) {
    if let Ok(mut clients) = SSE_CLIENTS.lock() {
        let msg = format!("data: {}\n\n", json_payload);
        clients.retain(|tx| match tx.try_send(msg.clone()) {
            Ok(()) => true,
            Err(mpsc::TrySendError::Full(_)) => true, // slow client, keep alive
            Err(mpsc::TrySendError::Disconnected(_)) => false,
        });
    }
}

#[derive(Deserialize)]
struct LoadSenseReq {
    name: String,
    gguf_path: String,
    il_start: Option<i32>,
    il_end: Option<i32>,
}

#[derive(Deserialize)]
struct LoadDirReq {
    dir: String,
}

#[derive(Deserialize)]
struct UnloadSenseReq {
    name: String,
}

#[derive(Deserialize)]
struct PulseReq {
    sense: String,
    #[serde(default)]
    onset: usize,
    #[serde(default)]
    attack: usize,
    #[serde(default)]
    sustain: usize,
    #[serde(default = "default_strength")]
    strength: f32,
    #[serde(default = "default_tokens")]
    tokens: usize,
    #[serde(default = "default_decay")]
    decay: f32,
    #[serde(default)]
    il_start: Option<i32>,
    #[serde(default)]
    il_end: Option<i32>,
    #[serde(default = "default_min_strength")]
    min_strength: f32,
    #[serde(default)]
    seq_id: Option<i32>,
    #[serde(default)]
    target_cos: Option<f32>,
}

#[derive(Deserialize)]
struct AmbientReq {
    sense: String,
    strength: f32,
}

#[derive(Deserialize)]
struct ConfigReq {
    il_start: Option<i32>,
    il_end: Option<i32>,
    update_interval: Option<usize>,
    mode: Option<CvecMode>,
    decode_only: Option<bool>,
    keep_warm: Option<bool>,
}

#[derive(Deserialize)]
struct TelemetryReq {
    enabled: bool,
    probe_layer: Option<i32>,
}

#[derive(Deserialize, Default)]
struct ClearReq {
    #[serde(default)]
    impulses_only: bool,
    #[serde(default)]
    hard: bool,
}

#[derive(Deserialize)]
struct RebindReq {
    host: String,
    #[serde(default)]
    port: Option<u16>,
}

fn default_strength() -> f32 {
    2.0
}
fn default_tokens() -> usize {
    24
}
fn default_decay() -> f32 {
    0.90
}

struct SseReader {
    rx: mpsc::Receiver<String>,
    buf: Vec<u8>,
    pos: usize,
}

impl Read for SseReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(msg) => {
                    self.buf = msg.into_bytes();
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let avail = &self.buf[self.pos..];
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.pos += n;
        Ok(n)
    }
}

pub fn parse_bind_host(raw: &str) -> Result<IpAddr, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("localhost") {
        return Ok(IpAddr::V4(Ipv4Addr::LOCALHOST));
    }
    if trimmed.eq_ignore_ascii_case("all") || trimmed == "*" {
        return Ok(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
    }
    trimmed
        .parse::<IpAddr>()
        .map_err(|_| format!("Invalid bind host IP: '{}'", raw))
}

pub fn bind_http_server(host: IpAddr, base_port: u16) -> Result<(Server, SocketAddr), String> {
    let mut last_err = String::new();
    for offset in 0..16u16 {
        let port = base_port.saturating_add(offset);
        let addr = SocketAddr::new(host, port);
        match Server::http(addr) {
            Ok(server) => return Ok((server, addr)),
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(format!(
        "Could not bind {}:{}..{}: {}",
        host,
        base_port,
        base_port.saturating_add(16),
        last_err
    ))
}

pub fn run_http_server(my_pid: u32) {
    let base_port: u16 = std::env::var("SENSORY_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(7777);

    let initial_host = match std::env::var("SENSORY_HOST") {
        Ok(raw) if !raw.trim().is_empty() => match parse_bind_host(&raw) {
            Ok(ip) => ip,
            Err(e) => {
                eprintln!(
                    "[SensoryBridge PID={}] Invalid SENSORY_HOST ({}); falling back to 127.0.0.1",
                    my_pid, e
                );
                IpAddr::V4(Ipv4Addr::LOCALHOST)
            }
        },
        _ => IpAddr::V4(Ipv4Addr::LOCALHOST),
    };

    let (mut server, mut bound_addr) = match bind_http_server(initial_host, base_port) {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("[SensoryBridge PID={}] FATAL: {}", my_pid, e);
            return;
        }
    };

    println!(
        "[SensoryBridge PID={}] HTTP REST API + SSE live at http://{}",
        my_pid, bound_addr
    );

    let json_header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    let cors_header = Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap();

    loop {
        let mut rebind_target: Option<(IpAddr, u16)> = None;
        let bound_host_str = bound_addr.ip().to_string();
        let port = bound_addr.port();

        for mut req in server.incoming_requests() {
            let url = req.url().split('?').next().unwrap_or("").to_string();
            let method = req.method().clone();

            if method == Method::Options {
                let resp = Response::empty(StatusCode(204))
                    .with_header(cors_header.clone())
                    .with_header(
                        Header::from_bytes(
                            &b"Access-Control-Allow-Methods"[..],
                            &b"GET, POST, OPTIONS"[..],
                        )
                        .unwrap(),
                    )
                    .with_header(
                        Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"Content-Type"[..])
                            .unwrap(),
                    );
                let _ = req.respond(resp);
                continue;
            }

            if method == Method::Get && url == "/telemetry/stream" {
                let (tx, rx) = mpsc::sync_channel::<String>(64);
                let _ = tx.try_send(": connected\n\n".to_string());
                if let Ok(mut clients) = SSE_CLIENTS.lock() {
                    clients.push(tx);
                }
                if let Ok(mut st) = STATE.lock() {
                    st.telemetry_enabled = true;
                    PROBE_LAYER.store(st.effective_probe_layer(), Ordering::Relaxed);
                }
                let cors_clone = cors_header.clone();
                std::thread::spawn(move || {
                    let reader = SseReader {
                        rx,
                        buf: Vec::new(),
                        pos: 0,
                    };
                    let resp = Response::new(
                        StatusCode(200),
                        vec![
                            Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..])
                                .unwrap(),
                            Header::from_bytes(&b"Cache-Control"[..], &b"no-cache"[..]).unwrap(),
                            cors_clone,
                        ],
                        reader,
                        None,
                        None,
                    );
                    let _ = req.respond(resp);
                });
                continue;
            }

            if method == Method::Post && url == "/rebind" {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                let (status_code, reply, pending) = match serde_json::from_str::<RebindReq>(&body) {
                    Ok(cfg) => match parse_bind_host(&cfg.host) {
                        Ok(new_ip) => {
                            let new_port = cfg.port.filter(|&p| p > 0).unwrap_or(port);
                            let same = new_ip == bound_addr.ip() && new_port == port;
                            let new_addr = SocketAddr::new(new_ip, new_port);
                            (
                                200,
                                serde_json::json!({
                                    "ok": true,
                                    "worker_pid": my_pid,
                                    "host": new_ip.to_string(),
                                    "port": new_port,
                                    "addr": new_addr.to_string(),
                                    "rebound": !same,
                                })
                                .to_string(),
                                if same { None } else { Some((new_ip, new_port)) },
                            )
                        }
                        Err(err) => (
                            400,
                            serde_json::json!({"ok": false, "error": err}).to_string(),
                            None,
                        ),
                    },
                    Err(e) => (
                        400,
                        serde_json::json!({"ok": false, "error": e.to_string()}).to_string(),
                        None,
                    ),
                };
                let _ = req.respond(
                    Response::from_string(reply)
                        .with_status_code(StatusCode(status_code))
                        .with_header(json_header.clone())
                        .with_header(cors_header.clone()),
                );
                if let Some(target) = pending {
                    rebind_target = Some(target);
                    break;
                }
                continue;
            }

            let mut body = String::new();
            if method == Method::Post {
                let _ = req.as_reader().read_to_string(&mut body);
            }

            let (status_code, reply) =
                handle_api_request(&method, &url, &body, my_pid, &bound_host_str, port);

            let _ = req.respond(
                Response::from_string(reply)
                    .with_status_code(StatusCode(status_code))
                    .with_header(json_header.clone())
                    .with_header(cors_header.clone()),
            );
        }

        if let Some((new_ip, new_port)) = rebind_target {
            server.unblock();
            drop(server);
            let mut rebound = Err(String::new());
            for attempt in 0..10 {
                match bind_http_server(new_ip, new_port) {
                    Ok(pair) => {
                        rebound = Ok(pair);
                        break;
                    }
                    Err(e) => {
                        rebound = Err(e);
                        if attempt < 9 {
                            std::thread::sleep(std::time::Duration::from_millis(25));
                        }
                    }
                }
            }
            match rebound {
                Ok((new_srv, new_addr)) => {
                    server = new_srv;
                    bound_addr = new_addr;
                    println!(
                        "[SensoryBridge PID={}] Rebound HTTP REST API + SSE to http://{}",
                        my_pid, bound_addr
                    );
                }
                Err(e) => {
                    eprintln!(
                        "[SensoryBridge PID={}] Rebind to {}:{} failed ({}); restoring http://{}",
                        my_pid, new_ip, new_port, e, bound_addr
                    );
                    match bind_http_server(bound_addr.ip(), bound_addr.port()) {
                        Ok((old_srv, old_addr)) => {
                            server = old_srv;
                            bound_addr = old_addr;
                        }
                        Err(e2) => {
                            eprintln!(
                                "[SensoryBridge PID={}] FATAL restoring HTTP server: {}",
                                my_pid, e2
                            );
                            return;
                        }
                    }
                }
            }
        } else {
            break;
        }
    }
}

fn handle_api_request(
    method: &Method,
    url: &str,
    body: &str,
    my_pid: u32,
    bound_host_str: &str,
    port: u16,
) -> (u16, String) {
    match (method, url) {
        (Method::Get, "/status") => match STATE.lock() {
            Ok(st) => {
                let primary_addr = st.hooked_targets.first().map(|(_, a)| *a).unwrap_or(0);
                let (eff_start, eff_end) = st.effective_layer_bounds();
                let hooked_targets: Vec<_> = st
                    .hooked_targets
                    .iter()
                    .map(|(n, a)| serde_json::json!({"symbol": n, "addr": format!("0x{:x}", a)}))
                    .collect();
                let caps = API.get().map(|a| {
                    serde_json::json!({
                        "cvec_mode": a.set_cvec_mode.is_some(),
                        "eval_callback": a.set_eval_callback.is_some(),
                        "batch_ext_info": a.batch_ext_n_tokens.is_some(),
                        "tensor_get": a.tensor_get.is_some(),
                    })
                });
                (
                    200,
                    serde_json::json!({
                        "status": "hooked",
                        "worker_pid": my_pid,
                        "host": bound_host_str,
                        "port": port,
                        "capabilities": caps,
                        "hooked_target_addr": format!("0x{:x}", primary_addr),
                        "hooked_targets": hooked_targets,
                        "total_decode_calls": st.total_decode_calls,
                        "tokens_intercepted": st.total_tokens_hooked,
                        "cvec_uploads": st.total_cvec_uploads,
                        "cvec_clears": st.total_cvec_clears,
                        "skipped_ctx_calls": st.skipped_ctx_calls,
                        "skipped_prefill_calls": st.skipped_prefill_calls,
                        "last_ctx_ptr": format!("0x{:x}", st.last_ctx_ptr),
                        "last_cvec_rc": st.last_cvec_rc,
                        "cvec_mode": st.cvec_mode,
                        "decode_only": st.decode_only,
                        "keep_warm": st.keep_warm,
                        "telemetry_enabled": st.telemetry_enabled,
                        "probe_layer": st.effective_probe_layer(),
                        "latest_cosines": st.latest_cosines,
                        "il_start": eff_start,
                        "il_end": eff_end,
                        "il_start_override": st.il_start,
                        "il_end_override": st.il_end,
                        "update_interval": st.update_interval,
                        "model": st.primary_model_info(),
                        "contexts": st.context_summaries(),
                        "loaded_senses": st.senses.keys().collect::<Vec<_>>(),
                        "sense_details": st.sense_summaries(),
                        "ambient": st.ambient,
                        "active_impulses": st.active_impulses,
                    })
                    .to_string(),
                )
            }
            Err(_) => (
                500,
                serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string(),
            ),
        },
        (Method::Get, "/telemetry") => match STATE.lock() {
            Ok(st) => (
                200,
                serde_json::json!({
                    "enabled": st.telemetry_enabled,
                    "probe_layer": st.effective_probe_layer(),
                    "latest_cosines": st.latest_cosines,
                    "latest": st.telemetry_history.back(),
                    "history": st.telemetry_history,
                })
                .to_string(),
            ),
            Err(_) => (
                500,
                serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string(),
            ),
        },
        (Method::Post, "/telemetry") => match serde_json::from_str::<TelemetryReq>(body) {
            Ok(cfg) => match STATE.lock() {
                Ok(mut st) => {
                    st.telemetry_enabled = cfg.enabled;
                    if let Some(pl) = cfg.probe_layer {
                        st.probe_layer = if pl <= 0 { None } else { Some(pl) };
                    }
                    let eff_pl = st.effective_probe_layer();
                    PROBE_LAYER.store(if cfg.enabled { eff_pl } else { -1 }, Ordering::Relaxed);
                    (
                        200,
                        serde_json::json!({
                            "ok": true,
                            "enabled": st.telemetry_enabled,
                            "probe_layer": eff_pl,
                        })
                        .to_string(),
                    )
                }
                Err(_) => (
                    500,
                    serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string(),
                ),
            },
            Err(e) => (
                400,
                serde_json::json!({"ok": false, "error": e.to_string()}).to_string(),
            ),
        },
        (Method::Post, "/load") => match serde_json::from_str::<LoadSenseReq>(body) {
            Ok(cfg) => match STATE.lock() {
                Ok(mut st) => match st.load_gguf_cvec(
                    &cfg.name,
                    &cfg.gguf_path,
                    cfg.il_start,
                    cfg.il_end,
                ) {
                    Ok(msg) => (
                        200,
                        serde_json::json!({
                            "ok": true,
                            "worker_pid": my_pid,
                            "message": msg
                        })
                        .to_string(),
                    ),
                    Err(err) => (
                        400,
                        serde_json::json!({"ok": false, "error": err}).to_string(),
                    ),
                },
                Err(_) => (
                    500,
                    serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string(),
                ),
            },
            Err(e) => (
                400,
                serde_json::json!({"ok": false, "error": e.to_string()}).to_string(),
            ),
        },
        (Method::Post, "/load-dir") => match serde_json::from_str::<LoadDirReq>(body) {
            Ok(cfg) => match STATE.lock() {
                Ok(mut st) => match st.load_dir(&cfg.dir) {
                    Ok(res) => {
                        println!(
                            "[SensoryBridge PID={}] Loaded {} sense(s) from '{}'",
                            my_pid,
                            res.loaded.len(),
                            res.dir
                        );
                        (
                            200,
                            serde_json::json!({
                                "ok": true,
                                "worker_pid": my_pid,
                                "dir": res.dir,
                                "loaded": res.loaded,
                                "skipped": res.skipped,
                                "errors": res.errors,
                            })
                            .to_string(),
                        )
                    }
                    Err(err) => (
                        400,
                        serde_json::json!({"ok": false, "error": err}).to_string(),
                    ),
                },
                Err(_) => (
                    500,
                    serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string(),
                ),
            },
            Err(e) => (
                400,
                serde_json::json!({"ok": false, "error": e.to_string()}).to_string(),
            ),
        },
        (Method::Post, "/unload") => match serde_json::from_str::<UnloadSenseReq>(body) {
            Ok(cfg) => match STATE.lock() {
                Ok(mut st) => {
                    let removed = st.unload_sense(&cfg.name);
                    (
                        200,
                        serde_json::json!({"ok": true, "removed": removed, "name": cfg.name})
                            .to_string(),
                    )
                }
                Err(_) => (
                    500,
                    serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string(),
                ),
            },
            Err(e) => (
                400,
                serde_json::json!({"ok": false, "error": e.to_string()}).to_string(),
            ),
        },
        (Method::Post, "/pulse") => match serde_json::from_str::<PulseReq>(body) {
            Ok(p) => {
                if !p.strength.is_finite() || !p.decay.is_finite() || !p.min_strength.is_finite() {
                    (
                        400,
                        serde_json::json!({"ok": false, "error": "strength, decay, and min_strength must be finite"})
                            .to_string(),
                    )
                } else if p.tokens == 0 && p.attack == 0 && p.sustain == 0 {
                    (
                        400,
                        serde_json::json!({"ok": false, "error": "pulse duration must be >= 1"})
                            .to_string(),
                    )
                } else {
                    match STATE.lock() {
                        Ok(mut st) => {
                            if !st.senses.contains_key(&p.sense) {
                                (
                                    404,
                                    serde_json::json!({
                                        "ok": false,
                                        "error": format!("Sense '{}' not loaded", p.sense)
                                    })
                                    .to_string(),
                                )
                            } else {
                                let imp = Impulse {
                                    name: p.sense,
                                    onset: p.onset,
                                    attack: p.attack,
                                    attack_elapsed: 0,
                                    sustain: p.sustain,
                                    strength: p.strength,
                                    decay: p.decay,
                                    remaining: p.tokens,
                                    il_start: p.il_start.map(|v| v.max(1)),
                                    il_end: p.il_end.map(|v| v.max(1)),
                                    min_strength: p.min_strength.max(0.0),
                                    seq_id: p.seq_id,
                                    target_cos: p.target_cos,
                                };
                                st.active_impulses.push(imp.clone());
                                println!("[SensoryBridge PID={}] Queued Pulse: {:?}", my_pid, imp);
                                (
                                    200,
                                    serde_json::json!({
                                        "ok": true,
                                        "worker_pid": my_pid,
                                        "queued": imp
                                    })
                                    .to_string(),
                                )
                            }
                        }
                        Err(_) => (
                            500,
                            serde_json::json!({"ok": false, "error": "state lock poisoned"})
                                .to_string(),
                        ),
                    }
                }
            }
            Err(e) => (
                400,
                serde_json::json!({"ok": false, "error": e.to_string()}).to_string(),
            ),
        },
        (Method::Post, "/ambient") => match serde_json::from_str::<AmbientReq>(body) {
            Ok(a) => {
                if !a.strength.is_finite() {
                    (
                        400,
                        serde_json::json!({"ok": false, "error": "strength must be finite"})
                            .to_string(),
                    )
                } else {
                    match STATE.lock() {
                        Ok(mut st) => {
                            if !st.senses.contains_key(&a.sense) {
                                (
                                    404,
                                    serde_json::json!({
                                        "ok": false,
                                        "error": format!("Sense '{}' not loaded", a.sense)
                                    })
                                    .to_string(),
                                )
                            } else {
                                if a.strength.abs() <= 1e-6 {
                                    st.ambient.remove(&a.sense);
                                } else {
                                    st.ambient.insert(a.sense.clone(), a.strength);
                                }
                                (
                                    200,
                                    serde_json::json!({"ok": true, "ambient": st.ambient})
                                        .to_string(),
                                )
                            }
                        }
                        Err(_) => (
                            500,
                            serde_json::json!({"ok": false, "error": "state lock poisoned"})
                                .to_string(),
                        ),
                    }
                }
            }
            Err(e) => (
                400,
                serde_json::json!({"ok": false, "error": e.to_string()}).to_string(),
            ),
        },
        (Method::Post, "/config") => match serde_json::from_str::<ConfigReq>(body) {
            Ok(cfg) => match STATE.lock() {
                Ok(mut st) => {
                    if let Some(s) = cfg.il_start {
                        st.il_start = if s <= 0 { None } else { Some(s) };
                    }
                    if let Some(e) = cfg.il_end {
                        st.il_end = if e <= 0 { None } else { Some(e) };
                    }
                    if let Some(iv) = cfg.update_interval {
                        st.update_interval = iv.max(1);
                    }
                    if let Some(mode) = cfg.mode {
                        st.cvec_mode = mode;
                    }
                    if let Some(donly) = cfg.decode_only {
                        st.decode_only = donly;
                    }
                    if let Some(kw) = cfg.keep_warm {
                        st.keep_warm = kw;
                    }
                    let (eff_s, eff_e) = st.effective_layer_bounds();
                    (
                        200,
                        serde_json::json!({
                            "ok": true,
                            "il_start": eff_s,
                            "il_end": eff_e,
                            "update_interval": st.update_interval,
                            "mode": st.cvec_mode,
                            "decode_only": st.decode_only,
                            "keep_warm": st.keep_warm,
                        })
                        .to_string(),
                    )
                }
                Err(_) => (
                    500,
                    serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string(),
                ),
            },
            Err(e) => (
                400,
                serde_json::json!({"ok": false, "error": e.to_string()}).to_string(),
            ),
        },
        (Method::Post, "/clear") => {
            let opts = serde_json::from_str::<ClearReq>(body).unwrap_or_default();
            match STATE.lock() {
                Ok(mut st) => {
                    st.active_impulses.clear();
                    if !opts.impulses_only {
                        st.ambient.clear();
                    }
                    if opts.hard {
                        st.hard_clear_requested = true;
                    }
                    (
                        200,
                        serde_json::json!({"ok": true, "cleared": true, "hard": opts.hard})
                            .to_string(),
                    )
                }
                Err(_) => (
                    500,
                    serde_json::json!({"ok": false, "error": "state lock poisoned"}).to_string(),
                ),
            }
        }
        _ => (
            404,
            serde_json::json!({
                "error": "Endpoints: GET /status, GET /telemetry, GET /telemetry/stream, POST /telemetry, POST /load, POST /load-dir, POST /unload, POST /pulse, POST /ambient, POST /config, POST /rebind, POST /clear"
            })
            .to_string(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bind_host_variants() {
        assert_eq!(parse_bind_host("").unwrap(), IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(
            parse_bind_host("localhost").unwrap(),
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        );
        assert_eq!(
            parse_bind_host("all").unwrap(),
            IpAddr::V4(Ipv4Addr::UNSPECIFIED)
        );
        assert_eq!(
            parse_bind_host("*").unwrap(),
            IpAddr::V4(Ipv4Addr::UNSPECIFIED)
        );
        assert_eq!(
            parse_bind_host("0.0.0.0").unwrap(),
            IpAddr::V4(Ipv4Addr::UNSPECIFIED)
        );
        assert!(parse_bind_host("not-an-ip").is_err());
    }

    /*#[test]
    fn rebinds_localhost_to_all_interfaces_on_same_port() {
        let probe = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let (srv, addr) = bind_http_server(IpAddr::V4(Ipv4Addr::LOCALHOST), port).unwrap();
        assert_eq!(addr.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
        let bound_port = addr.port();
        srv.unblock();
        drop(srv);

        let mut ok = false;
        for _ in 0..10 {
            if let Ok((srv2, addr2)) =
                bind_http_server(IpAddr::V4(Ipv4Addr::UNSPECIFIED), bound_port)
            {
                assert_eq!(addr2.ip(), IpAddr::V4(Ipv4Addr::UNSPECIFIED));
                assert_eq!(addr2.port(), bound_port);
                srv2.unblock();
                drop(srv2);
                ok = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(ok, "expected rebind from 127.0.0.1 to 0.0.0.0 to succeed");
    }*/
}
