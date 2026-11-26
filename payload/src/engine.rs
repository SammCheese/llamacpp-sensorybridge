use crate::ffi::{
    ModelInfo, LLAMA_CVEC_MODE_ADD, LLAMA_CVEC_MODE_CLAMPED, LLAMA_CVEC_MODE_NORM_PRESERVING,
};
use crate::gguf::{parse_gguf_cvec, SenseVector};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

pub fn default_min_strength() -> f32 {
    0.05
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CvecMode {
    Add,
    NormPreserving,
    Clamped,
}

impl CvecMode {
    pub fn to_ffi(self) -> i32 {
        match self {
            CvecMode::Add => LLAMA_CVEC_MODE_ADD,
            CvecMode::NormPreserving => LLAMA_CVEC_MODE_NORM_PRESERVING,
            CvecMode::Clamped => LLAMA_CVEC_MODE_CLAMPED,
        }
    }
}

/// Attack-Sustain-Release sensory impulse.
///
/// Phase timeline:
/// 1. `onset` > 0: delayed, contributes 0.
/// 2. `attack_elapsed < attack`: linearly ramps from `strength / attack` up to `strength`.
/// 3. `sustain > 0`: holds flat at peak `strength`.
/// 4. Release (`remaining` tokens): decays multiplicatively by `decay` each step until
///    `remaining == 0` or `|strength| <= min_strength`.
/// Optional `target_cos`: when live telemetry measures cosine >= `target_cos` for this sense,
/// the impulse smoothly enters release (closed-loop homeostatic control).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Impulse {
    pub name: String,
    #[serde(default)]
    pub onset: usize,
    #[serde(default)]
    pub attack: usize,
    #[serde(default)]
    pub attack_elapsed: usize,
    #[serde(default)]
    pub sustain: usize,
    pub strength: f32,
    pub decay: f32,
    pub remaining: usize,
    #[serde(default)]
    pub il_start: Option<i32>,
    #[serde(default)]
    pub il_end: Option<i32>,
    #[serde(default = "default_min_strength")]
    pub min_strength: f32,
    #[serde(default)]
    pub seq_id: Option<i32>,
    #[serde(default)]
    pub target_cos: Option<f32>,
}

impl Impulse {
    pub fn current_gain(&self) -> f32 {
        if self.onset > 0 {
            return 0.0;
        }
        if self.attack > 0 && self.attack_elapsed < self.attack {
            let frac = (self.attack_elapsed + 1) as f32 / (self.attack as f32);
            return self.strength * frac;
        }
        self.strength
    }

    /// Advance phase by 1 decode step. Returns `true` if impulse stays alive for future steps.
    pub fn advance(&mut self, live_cos: Option<f32>) -> bool {
        if self.onset > 0 {
            self.onset -= 1;
            return true;
        }

        // Closed-loop homeostatic check: if live proprioception already reached target_cos,
        // skip remaining attack/sustain and begin decaying immediately.
        if let (Some(target), Some(measured)) = (self.target_cos, live_cos) {
            let reached = if self.strength >= 0.0 {
                measured >= target
            } else {
                measured <= -target.abs()
            };
            if reached {
                self.attack_elapsed = self.attack;
                self.sustain = 0;
            }
        }

        if self.attack > 0 && self.attack_elapsed < self.attack {
            self.attack_elapsed += 1;
            return true;
        }

        if self.sustain > 0 {
            self.sustain -= 1;
            return true;
        }

        self.strength *= self.decay;
        self.remaining = self.remaining.saturating_sub(1);
        self.remaining > 0 && self.strength.abs() > self.min_strength
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SenseSummary {
    pub name: String,
    pub path: String,
    pub n_embd: usize,
    pub n_layers: usize,
    pub min_layer: i32,
    pub max_layer: i32,
    pub recommended_il_start: i32,
    pub recommended_il_end: i32,
}

#[derive(Clone, Debug, Serialize)]
pub struct LoadDirResult {
    pub dir: String,
    pub loaded: Vec<SenseSummary>,
    pub skipped: Vec<String>,
    pub errors: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct TelemetrySample {
    pub step: u64,
    pub ctx_ptr: String,
    pub layer: i32,
    pub residual_norm: f32,
    pub projections: HashMap<String, f32>,
    pub cosines: HashMap<String, f32>,
}

#[derive(Clone, Debug)]
pub struct ContextTracker {
    pub model: Option<ModelInfo>,
    pub decode_calls: u64,
    pub has_active_cvec: bool,
    pub applied_mode: Option<CvecMode>,
    pub eval_cb_attached: bool,
    pub last_applied_range: Option<(i32, i32)>,
    pub last_applied_buf: Vec<f32>,
    pub last_cvec_rc: i32,
    pub steps_since_upload: usize,
}

impl ContextTracker {
    fn new(model: Option<ModelInfo>) -> Self {
        Self {
            model,
            decode_calls: 0,
            has_active_cvec: false,
            applied_mode: None,
            eval_cb_attached: false,
            last_applied_range: None,
            last_applied_buf: Vec::new(),
            last_cvec_rc: 0,
            steps_since_upload: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ContextSummary {
    pub ctx_ptr: String,
    pub model: Option<ModelInfo>,
    pub decode_calls: u64,
    pub has_active_cvec: bool,
    pub applied_mode: Option<CvecMode>,
    pub eval_cb_attached: bool,
    pub applied_range: Option<(i32, i32)>,
    pub last_cvec_rc: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchMeta {
    pub n_tokens: i32,
    pub seq_id: Option<i32>,
}

impl Default for BatchMeta {
    fn default() -> Self {
        Self {
            n_tokens: 1,
            seq_id: None,
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum StepAction {
    None,
    Clear {
        n_embd: i32,
    },
    Apply {
        data: Vec<f32>,
        n_embd: i32,
        il_start: i32,
        il_end: i32,
    },
}

#[derive(Debug)]
pub struct StepPlan {
    pub set_mode: Option<CvecMode>,
    pub set_eval_cb: Option<bool>,
    pub action: StepAction,
}

pub struct SensoryState {
    pub il_start: Option<i32>,
    pub il_end: Option<i32>,
    pub cvec_mode: CvecMode,
    pub decode_only: bool,
    pub keep_warm: bool,
    pub hard_clear_requested: bool,
    pub update_interval: usize,
    pub telemetry_enabled: bool,
    pub probe_layer: Option<i32>,
    pub telemetry_history: VecDeque<TelemetrySample>,
    pub latest_cosines: HashMap<String, f32>,
    pub senses: HashMap<String, SenseVector>,
    pub ambient: HashMap<String, f32>,
    pub active_impulses: Vec<Impulse>,
    pub contexts: HashMap<usize, ContextTracker>,
    pub total_decode_calls: u64,
    pub total_tokens_hooked: u64,
    pub total_cvec_uploads: u64,
    pub total_cvec_clears: u64,
    pub skipped_ctx_calls: u64,
    pub skipped_prefill_calls: u64,
    pub last_ctx_ptr: usize,
    pub last_cvec_rc: i32,
    pub hooked_targets: Vec<(String, usize)>,
}

impl SensoryState {
    pub fn new() -> Self {
        Self {
            il_start: None,
            il_end: None,
            cvec_mode: CvecMode::NormPreserving,
            decode_only: true,
            keep_warm: true,
            hard_clear_requested: false,
            update_interval: 1,
            telemetry_enabled: false,
            probe_layer: None,
            telemetry_history: VecDeque::with_capacity(128),
            latest_cosines: HashMap::new(),
            senses: HashMap::new(),
            ambient: HashMap::new(),
            active_impulses: Vec::new(),
            contexts: HashMap::new(),
            total_decode_calls: 0,
            total_tokens_hooked: 0,
            total_cvec_uploads: 0,
            total_cvec_clears: 0,
            skipped_ctx_calls: 0,
            skipped_prefill_calls: 0,
            last_ctx_ptr: 0,
            last_cvec_rc: 0,
            hooked_targets: Vec::new(),
        }
    }

    pub fn insert_sense(&mut self, sense_name: &str, vec: SenseVector) -> String {
        let mut msg = format!(
            "Loaded sense '{}' ({} layers [{}..={}], recommended {}..={}, n_embd={}) from {}",
            sense_name,
            vec.layers.len(),
            vec.min_layer,
            vec.max_layer,
            vec.effective_il_start(),
            vec.effective_il_end(),
            vec.n_embd,
            vec.path
        );

        if let Some(primary) = self.primary_model_info() {
            if primary.n_embd != vec.n_embd {
                msg.push_str(&format!(
                    " [WARNING: active model '{}' has n_embd={}, mismatch with sense n_embd={}]",
                    primary.desc, primary.n_embd, vec.n_embd
                ));
            }
        }

        self.senses.insert(sense_name.to_string(), vec);
        msg
    }

    pub fn load_gguf_cvec(
        &mut self,
        sense_name: &str,
        path: &str,
        il_start: Option<i32>,
        il_end: Option<i32>,
    ) -> Result<String, String> {
        let mut vec = parse_gguf_cvec(path)?;
        if let Some(s) = il_start.filter(|&v| v > 0) {
            vec.recommended_il_start = Some(s);
        }
        if let Some(e) = il_end.filter(|&v| v > 0) {
            vec.recommended_il_end = Some(e);
        }
        Ok(self.insert_sense(sense_name, vec))
    }

    /// Auto-load all `.gguf` control vectors in `dir`, applying recommended `il_start`/`il_end`
    /// from `audit_report.json`, per-sense `.json` sidecars (in `dir` or `dir/senses`), or
    /// embedded `sensory.recommended_il_start` / `sensory.recommended_il_end` GGUF metadata.
    pub fn load_dir(&mut self, dir: &str) -> Result<LoadDirResult, String> {
        let root = std::path::Path::new(dir);
        if !root.exists() || !root.is_dir() {
            return Err(format!("Directory does not exist: '{}'", dir));
        }

        // Collect recommended (il_start, il_end) from JSON files in `dir` and `dir/senses`
        let mut json_bands: HashMap<String, (Option<i32>, Option<i32>)> = HashMap::new();
        let mut json_paths_to_scan: Vec<std::path::PathBuf> = Vec::new();
        for scan_dir in [root.to_path_buf(), root.join("senses")] {
            if let Ok(entries) = std::fs::read_dir(&scan_dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("json"))
                            .unwrap_or(false)
                    {
                        json_paths_to_scan.push(p);
                    }
                }
            }
        }
        // Scan audit_report.json first, then per-sense JSON files so explicit sidecars can override
        json_paths_to_scan.sort_by_key(|p| {
            let is_audit = p
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.eq_ignore_ascii_case("audit_report.json"))
                .unwrap_or(false);
            (!is_audit, p.clone())
        });

        let extract_band = |obj: &serde_json::Map<String, serde_json::Value>| -> (Option<i32>, Option<i32>) {
            let s = obj
                .get("recommended_il_start")
                .or_else(|| obj.get("il_start"))
                .and_then(|v| v.as_i64())
                .map(|v| v as i32)
                .filter(|&v| v > 0);
            let e = obj
                .get("recommended_il_end")
                .or_else(|| obj.get("il_end"))
                .and_then(|v| v.as_i64())
                .map(|v| v as i32)
                .filter(|&v| v > 0);
            (s, e)
        };

        for jp in json_paths_to_scan {
            let Ok(text) = std::fs::read_to_string(&jp) else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
                continue;
            };
            let Some(obj) = val.as_object() else {
                continue;
            };

            // Format A: audit_report.json -> { "senses": { "<name>": { "recommended_il_start": ..., "recommended_il_end": ... } } }
            if let Some(senses_map) = obj.get("senses").and_then(|v| v.as_object()) {
                for (name, entry) in senses_map {
                    if let Some(eobj) = entry.as_object() {
                        let (s, e) = extract_band(eobj);
                        if s.is_some() || e.is_some() {
                            json_bands.insert(name.to_lowercase(), (s, e));
                        }
                    }
                }
                continue;
            }

            // Format B: single-sense JSON -> { "name": "...", "il_start": ..., "il_end": ... }
            let (direct_s, direct_e) = extract_band(obj);
            if direct_s.is_some() || direct_e.is_some() {
                let raw_name = obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .or_else(|| jp.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string()))
                    .unwrap_or_default();
                let clean = raw_name
                    .strip_prefix("sense_")
                    .unwrap_or(&raw_name)
                    .to_lowercase();
                if !clean.is_empty() {
                    json_bands.insert(clean, (direct_s, direct_e));
                }
                continue;
            }

            // Format C: multi-sense JSON map -> { "<name>": { "il_start": ..., "il_end": ... } }
            for (name, entry) in obj {
                if let Some(eobj) = entry.as_object() {
                    let (s, e) = extract_band(eobj);
                    if s.is_some() || e.is_some() {
                        json_bands.insert(name.to_lowercase(), (s, e));
                    }
                }
            }
        }

        // Scan all *.gguf files in `dir`
        let mut gguf_files: Vec<std::path::PathBuf> = Vec::new();
        let entries = std::fs::read_dir(root)
            .map_err(|e| format!("Failed to read directory '{}': {}", dir, e))?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
            {
                gguf_files.push(p);
            }
        }
        gguf_files.sort();

        let mut loaded = Vec::new();
        let mut skipped = Vec::new();
        let mut errors = Vec::new();

        for gp in gguf_files {
            let fname = gp
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let stem = gp
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();

            if stem.to_lowercase().starts_with("thought_axis") {
                skipped.push(fname);
                continue;
            }

            let path_str = gp.to_string_lossy().to_string();
            match parse_gguf_cvec(&path_str) {
                Ok(mut vec) => {
                    let fallback_name = stem.strip_prefix("sense_").unwrap_or(&stem).to_string();
                    let sense_name = vec
                        .meta_name
                        .clone()
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| fallback_name.clone());

                    // JSON sidecar / audit_report overrides take precedence over GGUF metadata
                    if let Some(&(js, je)) = json_bands
                        .get(&sense_name.to_lowercase())
                        .or_else(|| json_bands.get(&fallback_name.to_lowercase()))
                    {
                        if js.is_some() {
                            vec.recommended_il_start = js;
                        }
                        if je.is_some() {
                            vec.recommended_il_end = je;
                        }
                    }

                    let summary = SenseSummary {
                        name: sense_name.clone(),
                        path: vec.path.clone(),
                        n_embd: vec.n_embd,
                        n_layers: vec.layers.len(),
                        min_layer: vec.min_layer,
                        max_layer: vec.max_layer,
                        recommended_il_start: vec.effective_il_start(),
                        recommended_il_end: vec.effective_il_end(),
                    };
                    let _ = self.insert_sense(&sense_name, vec);
                    loaded.push(summary);
                }
                Err(err) => {
                    errors.push(format!("{}: {}", fname, err));
                }
            }
        }

        Ok(LoadDirResult {
            dir: root.to_string_lossy().to_string(),
            loaded,
            skipped,
            errors,
        })
    }

    pub fn unload_sense(&mut self, sense_name: &str) -> bool {
        let removed = self.senses.remove(sense_name).is_some();
        self.ambient.remove(sense_name);
        self.active_impulses.retain(|imp| imp.name != sense_name);
        self.latest_cosines.remove(sense_name);
        removed
    }

    pub fn primary_model_info(&self) -> Option<&ModelInfo> {
        self.contexts
            .values()
            .filter_map(|c| c.model.as_ref())
            .max_by_key(|m| (m.n_layer, m.n_embd))
    }

    pub fn effective_layer_bounds(&self) -> (i32, i32) {
        let start = self.il_start.unwrap_or_else(|| {
            self.senses
                .values()
                .map(|s| s.effective_il_start())
                .min()
                .unwrap_or(1)
        });
        let end = self.il_end.unwrap_or_else(|| {
            self.senses
                .values()
                .map(|s| s.effective_il_end())
                .max()
                .or_else(|| self.primary_model_info().map(|m| (m.n_layer - 1).max(1)))
                .unwrap_or(1)
        });
        (start, end)
    }

    pub fn effective_probe_layer(&self) -> i32 {
        if let Some(pl) = self.probe_layer {
            return pl.max(1);
        }
        let (s, e) = self.effective_layer_bounds();
        ((s + e) / 2).max(1)
    }

    pub fn sense_summaries(&self) -> Vec<SenseSummary> {
        let mut list: Vec<SenseSummary> = self
            .senses
            .iter()
            .map(|(name, v)| SenseSummary {
                name: name.clone(),
                path: v.path.clone(),
                n_embd: v.n_embd,
                n_layers: v.layers.len(),
                min_layer: v.min_layer,
                max_layer: v.max_layer,
                recommended_il_start: v.effective_il_start(),
                recommended_il_end: v.effective_il_end(),
            })
            .collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        list
    }

    pub fn context_summaries(&self) -> Vec<ContextSummary> {
        let mut list: Vec<ContextSummary> = self
            .contexts
            .iter()
            .map(|(&ptr, c)| ContextSummary {
                ctx_ptr: format!("0x{:x}", ptr),
                model: c.model.clone(),
                decode_calls: c.decode_calls,
                has_active_cvec: c.has_active_cvec,
                applied_mode: c.applied_mode,
                eval_cb_attached: c.eval_cb_attached,
                applied_range: c.last_applied_range,
                last_cvec_rc: c.last_cvec_rc,
            })
            .collect();
        list.sort_by(|a, b| b.decode_calls.cmp(&a.decode_calls));
        list
    }

    pub fn record_cvec_rc(&mut self, ctx_ptr: usize, rc: i32) {
        self.last_cvec_rc = rc;
        if let Some(tracker) = self.contexts.get_mut(&ctx_ptr) {
            tracker.last_cvec_rc = rc;
        }
    }

    /// Record a live proprioception hidden-state vector from `l_out-{layer}` and project onto
    /// all loaded senses that have a direction vector at `layer`.
    pub fn record_probe_hidden(&mut self, ctx_ptr: usize, layer: i32, hidden: &[f32]) -> TelemetrySample {
        let mut h_sq = 0.0f64;
        for &x in hidden {
            h_sq += (x as f64) * (x as f64);
        }
        let h_norm = (h_sq.sqrt() as f32).max(1e-8);

        let mut projections = HashMap::new();
        let mut cosines = HashMap::new();

        for (name, sense) in &self.senses {
            if sense.n_embd != hidden.len() {
                continue;
            }
            let Some(dir) = sense.layers.get(&layer) else {
                continue;
            };
            let mut dot = 0.0f64;
            let mut d_sq = 0.0f64;
            for (&h, &v) in hidden.iter().zip(dir.iter()) {
                dot += (h as f64) * (v as f64);
                d_sq += (v as f64) * (v as f64);
            }
            let d_norm = (d_sq.sqrt() as f32).max(1e-8);
            let proj_unit = (dot as f32) / d_norm;
            let cos = proj_unit / h_norm;
            projections.insert(name.clone(), proj_unit);
            cosines.insert(name.clone(), cos);
            self.latest_cosines.insert(name.clone(), cos);
        }

        let sample = TelemetrySample {
            step: self.total_tokens_hooked,
            ctx_ptr: format!("0x{:x}", ctx_ptr),
            layer,
            residual_norm: h_norm,
            projections,
            cosines,
        };

        if self.telemetry_history.len() >= 128 {
            self.telemetry_history.pop_front();
        }
        self.telemetry_history.push_back(sample.clone());
        sample
    }

    /// Advance one decode step for `ctx_ptr` and compute the minimal native updates needed.
    pub fn compute_step(
        &mut self,
        ctx_ptr: usize,
        queried_model: Option<ModelInfo>,
        batch: BatchMeta,
    ) -> StepPlan {
        self.total_decode_calls += 1;
        self.last_ctx_ptr = ctx_ptr;

        let tracker = self
            .contexts
            .entry(ctx_ptr)
            .or_insert_with(|| ContextTracker::new(queried_model.clone()));
        tracker.decode_calls += 1;
        if tracker.model.is_none() && queried_model.is_some() {
            tracker.model = queried_model;
        }

        let ctx_model = tracker.model.clone();
        let had_active_cvec = tracker.has_active_cvec;
        let last_range = tracker.last_applied_range;

        // Skip MTP / nextn draft contexts (n_layer == 0, e.g. gemma4_assistant) or 1-layer
        // auxiliary contexts unconditionally: llama_adapter_cvec only has tensors for 1..n_layer-1.
        if let Some(ref m) = ctx_model {
            if m.n_layer <= 1 {
                self.skipped_ctx_calls += 1;
                return StepPlan {
                    set_mode: None,
                    set_eval_cb: None,
                    action: StepAction::None,
                };
            }
        }

        let set_mode = if tracker.applied_mode != Some(self.cvec_mode) {
            tracker.applied_mode = Some(self.cvec_mode);
            Some(self.cvec_mode)
        } else {
            None
        };

        let set_eval_cb = if tracker.eval_cb_attached != self.telemetry_enabled {
            tracker.eval_cb_attached = self.telemetry_enabled;
            Some(self.telemetry_enabled)
        } else {
            None
        };

        // Decode-only gating: during prompt prefill (`n_tokens > 1`), do not consume impulse ticks.
        // If cvec is currently non-zero on this context, zero it out cleanly for prompt prefill.
        if self.decode_only && batch.n_tokens > 1 {
            self.skipped_prefill_calls += 1;
            if had_active_cvec {
                let n_embd = ctx_model
                    .as_ref()
                    .map(|m| m.n_embd)
                    .or_else(|| self.senses.values().next().map(|s| s.n_embd))
                    .unwrap_or(0);
                if n_embd > 0 {
                    let action = self.make_zero_or_clear_action(ctx_ptr, n_embd, last_range, false);
                    return StepPlan {
                        set_mode,
                        set_eval_cb,
                        action,
                    };
                }
            }
            return StepPlan {
                set_mode,
                set_eval_cb,
                action: StepAction::None,
            };
        }

        let has_any_pending = !self.active_impulses.is_empty() || !self.ambient.is_empty();

        // Skip draft models with different n_embd without consuming impulse steps.
        if let Some(ref m) = ctx_model {
            if has_any_pending {
                let any_matching = self.active_impulses.iter().any(|imp| {
                    self.senses
                        .get(&imp.name)
                        .map(|s| s.n_embd == m.n_embd)
                        .unwrap_or(false)
                }) || self.ambient.iter().any(|(name, &strg)| {
                    strg.abs() > 1e-6
                        && self
                            .senses
                            .get(name)
                            .map(|s| s.n_embd == m.n_embd)
                            .unwrap_or(false)
                });

                if !any_matching {
                    if had_active_cvec {
                        let action = self.make_zero_or_clear_action(ctx_ptr, m.n_embd, last_range, true);
                        return StepPlan {
                            set_mode,
                            set_eval_cb,
                            action,
                        };
                    }
                    self.skipped_ctx_calls += 1;
                    return StepPlan {
                        set_mode,
                        set_eval_cb,
                        action: StepAction::None,
                    };
                }
            }
        }

        self.total_tokens_hooked += 1;

        if !has_any_pending {
            let hard = self.hard_clear_requested;
            self.hard_clear_requested = false;
            if had_active_cvec || hard {
                let n_embd = ctx_model
                    .as_ref()
                    .map(|m| m.n_embd)
                    .or_else(|| self.senses.values().next().map(|s| s.n_embd))
                    .unwrap_or(0);
                if n_embd > 0 {
                    let action = self.make_zero_or_clear_action(ctx_ptr, n_embd, last_range, hard);
                    return StepPlan {
                        set_mode,
                        set_eval_cb,
                        action,
                    };
                }
            }
            return StepPlan {
                set_mode,
                set_eval_cb,
                action: StepAction::None,
            };
        }

        let target_n_embd = match ctx_model.as_ref() {
            Some(m) => m.n_embd,
            None => match self
                .active_impulses
                .iter()
                .filter_map(|imp| self.senses.get(&imp.name).map(|s| s.n_embd))
                .next()
                .or_else(|| {
                    self.ambient
                        .keys()
                        .filter_map(|k| self.senses.get(k).map(|s| s.n_embd))
                        .next()
                }) {
                Some(e) => e,
                None => {
                    return StepPlan {
                        set_mode,
                        set_eval_cb,
                        action: StepAction::None,
                    };
                }
            },
        };

        let max_valid_layer = ctx_model
            .as_ref()
            .map(|m| (m.n_layer - 1).max(1))
            .unwrap_or(i32::MAX);

        let mut contributions: Vec<(String, f32, i32, i32)> = Vec::new();

        for (name, &strength) in &self.ambient {
            if strength.abs() <= 1e-6 {
                continue;
            }
            if let Some(sense) = self.senses.get(name) {
                if sense.n_embd == target_n_embd {
                    let s = self.il_start.unwrap_or_else(|| sense.effective_il_start()).max(1);
                    let e = self.il_end.unwrap_or_else(|| sense.effective_il_end()).min(max_valid_layer);
                    if s <= e {
                        contributions.push((name.clone(), strength, s, e));
                    }
                }
            }
        }

        let mut surviving = Vec::with_capacity(self.active_impulses.len());
        let impulses = std::mem::take(&mut self.active_impulses);
        for mut imp in impulses {
            // Per-sequence gating: if pulse targets a specific seq_id and batch doesn't match, keep untouched.
            if let (Some(target_seq), Some(batch_seq)) = (imp.seq_id, batch.seq_id) {
                if target_seq != batch_seq {
                    surviving.push(imp);
                    continue;
                }
            }

            let Some(sense) = self.senses.get(&imp.name) else {
                continue;
            };
            if sense.n_embd != target_n_embd {
                surviving.push(imp);
                continue;
            }

            let gain = imp.current_gain();
            if gain.abs() > 1e-6 {
                let s = imp
                    .il_start
                    .or(self.il_start)
                    .unwrap_or_else(|| sense.effective_il_start())
                    .max(1);
                let e = imp
                    .il_end
                    .or(self.il_end)
                    .unwrap_or_else(|| sense.effective_il_end())
                    .min(max_valid_layer);
                if s <= e {
                    contributions.push((imp.name.clone(), gain, s, e));
                }
            }

            let live_cos = self.latest_cosines.get(&imp.name).copied();
            if imp.advance(live_cos) {
                surviving.push(imp);
            }
        }
        self.active_impulses = surviving;

        if contributions.is_empty() {
            if had_active_cvec {
                let action = self.make_zero_or_clear_action(ctx_ptr, target_n_embd, last_range, false);
                return StepPlan {
                    set_mode,
                    set_eval_cb,
                    action,
                };
            }
            return StepPlan {
                set_mode,
                set_eval_cb,
                action: StepAction::None,
            };
        }

        let mut eff_il_start = contributions.iter().map(|c| c.2).min().unwrap();
        let mut eff_il_end = contributions.iter().map(|c| c.3).max().unwrap();

        // When keep_warm is enabled and a wider/same range is already warm on the context,
        // keep the union range stable so llama.cpp never triggers sched_reserve()!
        if self.keep_warm {
            if let Some((prev_s, prev_e)) = last_range {
                eff_il_start = eff_il_start.min(prev_s).max(1);
                eff_il_end = eff_il_end.max(prev_e).min(max_valid_layer);
            }
        }

        let buf_len = (eff_il_end as usize) * target_n_embd;
        let mut blended = vec![0.0f32; buf_len];

        for (name, strength, c_start, c_end) in &contributions {
            if let Some(sense) = self.senses.get(name) {
                for (&il, vec) in &sense.layers {
                    if il >= *c_start && il <= *c_end {
                        let row_offset = ((il - 1) as usize) * target_n_embd;
                        let dst = &mut blended[row_offset..row_offset + target_n_embd];
                        for (b, &v) in dst.iter_mut().zip(vec.iter()) {
                            *b += strength * v;
                        }
                    }
                }
            }
        }

        let interval = self.update_interval.max(1);
        let tracker = self.contexts.get_mut(&ctx_ptr).unwrap();

        if tracker.has_active_cvec && tracker.last_applied_range == Some((eff_il_start, eff_il_end))
        {
            if tracker.last_applied_buf == blended {
                tracker.steps_since_upload += 1;
                return StepPlan {
                    set_mode,
                    set_eval_cb,
                    action: StepAction::None,
                };
            }
            if interval > 1 && tracker.steps_since_upload < interval {
                tracker.steps_since_upload += 1;
                return StepPlan {
                    set_mode,
                    set_eval_cb,
                    action: StepAction::None,
                };
            }
        }

        tracker.has_active_cvec = true;
        tracker.last_applied_range = Some((eff_il_start, eff_il_end));
        tracker.last_applied_buf = blended.clone();
        tracker.steps_since_upload = 1;
        self.total_cvec_uploads += 1;

        StepPlan {
            set_mode,
            set_eval_cb,
            action: StepAction::Apply {
                data: blended,
                n_embd: target_n_embd as i32,
                il_start: eff_il_start,
                il_end: eff_il_end,
            },
        }
    }

    fn make_zero_or_clear_action(
        &mut self,
        ctx_ptr: usize,
        n_embd: usize,
        last_range: Option<(i32, i32)>,
        force_hard_clear: bool,
    ) -> StepAction {
        let tracker = self.contexts.get_mut(&ctx_ptr).unwrap();

        if self.keep_warm && !force_hard_clear {
            if let Some((il_start, il_end)) = last_range {
                let zero_buf = vec![0.0f32; (il_end as usize) * n_embd];
                if tracker.last_applied_buf == zero_buf {
                    return StepAction::None;
                }
                tracker.last_applied_buf = zero_buf.clone();
                tracker.steps_since_upload = 1;
                self.total_cvec_uploads += 1;
                return StepAction::Apply {
                    data: zero_buf,
                    n_embd: n_embd as i32,
                    il_start,
                    il_end,
                };
            }
        }

        tracker.has_active_cvec = false;
        tracker.last_applied_range = None;
        tracker.last_applied_buf.clear();
        tracker.steps_since_upload = 0;
        self.total_cvec_clears += 1;
        StepAction::Clear {
            n_embd: n_embd as i32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::SenseVector;

    fn mock_sense(n_embd: usize, entries: &[(i32, Vec<f32>)]) -> SenseVector {
        let mut layers = HashMap::new();
        let mut min_layer = i32::MAX;
        let mut max_layer = i32::MIN;
        for (il, v) in entries {
            min_layer = min_layer.min(*il);
            max_layer = max_layer.max(*il);
            layers.insert(*il, v.clone());
        }
        SenseVector {
            path: "test.gguf".to_string(),
            n_embd,
            layers,
            min_layer,
            max_layer,
            meta_name: None,
            recommended_il_start: None,
            recommended_il_end: None,
        }
    }

    fn mock_model(n_embd: usize, n_layer: i32) -> ModelInfo {
        ModelInfo {
            n_embd,
            n_layer,
            n_layer_nextn: 0,
            desc: "test-model".to_string(),
        }
    }

    fn simple_impulse(name: &str, strength: f32, decay: f32, remaining: usize) -> Impulse {
        Impulse {
            name: name.into(),
            onset: 0,
            attack: 0,
            attack_elapsed: 0,
            sustain: 0,
            strength,
            decay,
            remaining,
            il_start: None,
            il_end: None,
            min_strength: 0.05,
            seq_id: None,
            target_cos: None,
        }
    }

    #[test]
    fn missing_layers_stay_zero_and_clamped_to_n_layer_minus_1() {
        let mut st = SensoryState::new();
        st.keep_warm = false;
        st.insert_sense(
            "warmth",
            mock_sense(2, &[(2, vec![1.0, 2.0]), (5, vec![9.0, 9.0])]),
        );
        st.il_start = Some(2);
        st.il_end = Some(5);
        st.active_impulses.push(simple_impulse("warmth", 2.0, 1.0, 1));

        let plan = st.compute_step(0x1000, Some(mock_model(2, 5)), BatchMeta::default());
        match plan.action {
            StepAction::Apply {
                data,
                n_embd,
                il_start,
                il_end,
            } => {
                assert_eq!(n_embd, 2);
                assert_eq!(il_start, 2);
                assert_eq!(il_end, 4);
                assert_eq!(data, vec![0.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
            }
            other => panic!("expected Apply, got {:?}", other),
        }

        let plan2 = st.compute_step(0x1000, None, BatchMeta::default());
        assert_eq!(plan2.action, StepAction::Clear { n_embd: 2 });
        assert_eq!(
            st.compute_step(0x1000, None, BatchMeta::default()).action,
            StepAction::None
        );
    }

    #[test]
    fn keep_warm_uploads_zeros_instead_of_clearing_graph_topology() {
        let mut st = SensoryState::new();
        st.keep_warm = true;
        st.insert_sense("focus", mock_sense(2, &[(2, vec![1.0, 0.0])]));
        st.active_impulses.push(simple_impulse("focus", 2.0, 1.0, 1));

        assert!(matches!(
            st.compute_step(0x2000, Some(mock_model(2, 4)), BatchMeta::default()).action,
            StepAction::Apply { il_start: 2, il_end: 2, .. }
        ));
        // After pulse finishes, keep_warm uploads zeros on same range [2..=2] instead of Clear
        match st.compute_step(0x2000, None, BatchMeta::default()).action {
            StepAction::Apply { data, il_start, il_end, .. } => {
                assert_eq!((il_start, il_end), (2, 2));
                assert_eq!(data, vec![0.0, 0.0, 0.0, 0.0]);
            }
            other => panic!("expected zero-buffer Apply, got {:?}", other),
        }
        // Subsequent idle tokens skip upload completely!
        assert_eq!(
            st.compute_step(0x2000, None, BatchMeta::default()).action,
            StepAction::None
        );
    }

    #[test]
    fn decode_only_skips_prompt_prefill_and_preserves_impulse() {
        let mut st = SensoryState::new();
        st.decode_only = true;
        st.insert_sense("warm", mock_sense(2, &[(1, vec![1.0, 0.0])]));
        st.active_impulses.push(simple_impulse("warm", 2.0, 0.5, 2));

        // Prompt prefill batch (n_tokens = 128) does NOT consume impulse
        let pre = st.compute_step(
            0x3000,
            Some(mock_model(2, 4)),
            BatchMeta { n_tokens: 128, seq_id: Some(0) },
        );
        assert_eq!(pre.action, StepAction::None);
        assert_eq!(st.skipped_prefill_calls, 1);
        assert_eq!(st.active_impulses[0].remaining, 2);

        // Single-token generation fires step 1
        let gen1 = st.compute_step(
            0x3000,
            None,
            BatchMeta { n_tokens: 1, seq_id: Some(0) },
        );
        assert!(matches!(gen1.action, StepAction::Apply { .. }));
        assert_eq!(st.active_impulses[0].remaining, 1);
    }

    #[test]
    fn asr_envelope_ramps_sustains_and_decays() {
        let mut st = SensoryState::new();
        st.insert_sense("wave", mock_sense(2, &[(1, vec![1.0, 0.0])]));
        let mut imp = simple_impulse("wave", 2.0, 0.5, 2);
        imp.attack = 2;
        imp.sustain = 1;
        st.active_impulses.push(imp);

        // Step 1 (attack 1/2): gain = 1.0
        match st.compute_step(0x4000, Some(mock_model(2, 4)), BatchMeta::default()).action {
            StepAction::Apply { data, .. } => assert_eq!(data, vec![1.0, 0.0]),
            other => panic!("expected Apply, got {:?}", other),
        }
        // Step 2 (attack 2/2): gain = 2.0
        match st.compute_step(0x4000, None, BatchMeta::default()).action {
            StepAction::Apply { data, .. } => assert_eq!(data, vec![2.0, 0.0]),
            other => panic!("expected Apply, got {:?}", other),
        }
        // Step 3 (sustain 1/1): gain = 2.0 (identical -> skipped upload!)
        assert_eq!(
            st.compute_step(0x4000, None, BatchMeta::default()).action,
            StepAction::None
        );
        // Step 4 (release 1/2): gain = 2.0 (identical -> skipped, decays to 1.0 afterwards)
        assert_eq!(
            st.compute_step(0x4000, None, BatchMeta::default()).action,
            StepAction::None
        );
        // Step 5 (release 2/2): gain = 1.0
        match st.compute_step(0x4000, None, BatchMeta::default()).action {
            StepAction::Apply { data, .. } => assert_eq!(data, vec![1.0, 0.0]),
            other => panic!("expected Apply, got {:?}", other),
        }
    }

    #[test]
    fn proprioception_closes_loop_on_target_cos() {
        let mut st = SensoryState::new();
        st.insert_sense("warm", mock_sense(2, &[(1, vec![1.0, 0.0])]));
        let mut imp = simple_impulse("warm", 2.0, 0.5, 2);
        imp.sustain = 10;
        imp.target_cos = Some(0.5);
        st.active_impulses.push(imp);

        // Live telemetry reads strong alignment (cos = 0.8 >= 0.5)
        let sample = st.record_probe_hidden(0x5000, 1, &[8.0, 6.0]);
        assert!((sample.cosines["warm"] - 0.8).abs() < 1e-5);

        // Step 1 immediately exits sustain into decay because target_cos was reached!
        let _ = st.compute_step(0x5000, Some(mock_model(2, 4)), BatchMeta::default());
        assert_eq!(st.active_impulses[0].sustain, 0);
        assert_eq!(st.active_impulses[0].remaining, 1);
    }

    #[test]
    fn mtp_draft_context_with_n_layer_zero_is_skipped_without_touching_cvec() {
        let mut st = SensoryState::new();
        st.insert_sense("warm", mock_sense(2816, &[(16, vec![1.0; 2816])]));
        st.active_impulses.push(simple_impulse("warm", 2.0, 0.9, 5));

        let mtp_draft = ModelInfo {
            n_embd: 1024,
            n_layer: 0,
            n_layer_nextn: 4,
            desc: "gemma4_assistant".to_string(),
        };

        let plan = st.compute_step(0xD000, Some(mtp_draft), BatchMeta::default());
        assert_eq!(plan.action, StepAction::None);
        assert!(plan.set_mode.is_none());
        assert!(plan.set_eval_cb.is_none());
        assert_eq!(st.skipped_ctx_calls, 1);
        assert_eq!(st.active_impulses[0].remaining, 5);
    }

    #[test]
    fn load_dir_reads_gguf_and_audit_report_recommended_bands() {
        let tmp = std::env::temp_dir().join(format!(
            "sensory_payload_load_dir_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Write a minimal valid GGUF with direction.1..direction.4 (n_embd = 2)
        let write_mini_gguf = |path: &std::path::Path| {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&4u64.to_le_bytes()); // 4 tensors
            buf.extend_from_slice(&0u64.to_le_bytes()); // 0 kv
            let mut data = Vec::new();
            let mut offsets = Vec::new();
            for il in 1..=4i32 {
                let rem = data.len() % 32;
                if rem != 0 {
                    data.resize(data.len() + (32 - rem), 0);
                }
                offsets.push(data.len() as u64);
                let v = [il as f32, 0.0f32];
                for f in v {
                    data.extend_from_slice(&f.to_le_bytes());
                }
            }
            for (idx, il) in (1..=4i32).enumerate() {
                let name = format!("direction.{}", il);
                buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
                buf.extend_from_slice(&1u32.to_le_bytes());
                buf.extend_from_slice(&2u64.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes()); // F32
                buf.extend_from_slice(&offsets[idx].to_le_bytes());
            }
            let rem = buf.len() % 32;
            if rem != 0 {
                buf.resize(buf.len() + (32 - rem), 0);
            }
            buf.extend_from_slice(&data);
            std::fs::write(path, buf).unwrap();
        };

        write_mini_gguf(&tmp.join("sense_warm_touch.gguf"));
        write_mini_gguf(&tmp.join("sense_sharp_jolt.gguf"));
        write_mini_gguf(&tmp.join("thought_axis_gemma4.gguf")); // should be skipped

        let audit = serde_json::json!({
            "senses": {
                "warm_touch": { "recommended_il_start": 2, "recommended_il_end": 3 },
                "sharp_jolt": { "recommended_il_start": 3, "recommended_il_end": 4 }
            }
        });
        std::fs::write(tmp.join("audit_report.json"), audit.to_string()).unwrap();

        let mut st = SensoryState::new();
        let res = st.load_dir(tmp.to_str().unwrap()).unwrap();
        assert_eq!(res.loaded.len(), 2);
        assert_eq!(res.skipped, vec!["thought_axis_gemma4.gguf".to_string()]);
        assert!(res.errors.is_empty());

        assert_eq!(st.senses["warm_touch"].effective_il_start(), 2);
        assert_eq!(st.senses["warm_touch"].effective_il_end(), 3);
        assert_eq!(st.senses["sharp_jolt"].effective_il_start(), 3);
        assert_eq!(st.senses["sharp_jolt"].effective_il_end(), 4);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
