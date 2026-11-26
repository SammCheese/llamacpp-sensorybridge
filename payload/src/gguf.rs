use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

// Matches ggml_type enum values in ggml/include/ggml.h
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_BF16: u32 = 30;

// Matches gguf_type enum values in ggml/include/gguf.h
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Clone, Debug)]
pub struct SenseVector {
    pub path: String,
    pub n_embd: usize,
    // 1-based layer index -> direction vector of length n_embd
    // matches llama.cpp common_control_vector_load_one (direction.<il>, il >= 1)
    pub layers: HashMap<i32, Vec<f32>>,
    pub min_layer: i32,
    pub max_layer: i32,
    pub meta_name: Option<String>,
    pub recommended_il_start: Option<i32>,
    pub recommended_il_end: Option<i32>,
}

impl SenseVector {
    pub fn effective_il_start(&self) -> i32 {
        self.recommended_il_start.unwrap_or(self.min_layer).max(1)
    }

    pub fn effective_il_end(&self) -> i32 {
        self.recommended_il_end.unwrap_or(self.max_layer).max(1)
    }
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> std::io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> std::io::Result<String> {
    let len = read_u64(r)? as usize;
    if len > 16 * 1024 * 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("GGUF string too large: {} bytes", len),
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32) -> std::io::Result<()> {
    match vtype {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => {
            r.seek(SeekFrom::Current(1))?;
        }
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => {
            r.seek(SeekFrom::Current(2))?;
        }
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => {
            r.seek(SeekFrom::Current(4))?;
        }
        GGUF_TYPE_STRING => {
            let _ = read_gguf_string(r)?;
        }
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            match elem_type {
                GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => {
                    r.seek(SeekFrom::Current(count as i64))?;
                }
                GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => {
                    r.seek(SeekFrom::Current((count * 2) as i64))?;
                }
                GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => {
                    r.seek(SeekFrom::Current((count * 4) as i64))?;
                }
                GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => {
                    r.seek(SeekFrom::Current((count * 8) as i64))?;
                }
                _ => {
                    for _ in 0..count {
                        skip_gguf_value(r, elem_type)?;
                    }
                }
            }
        }
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => {
            r.seek(SeekFrom::Current(8))?;
        }
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unknown GGUF KV type {}", vtype),
            ));
        }
    }
    Ok(())
}

/// Convert IEEE-754 binary16 (half) to f32.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            // subnormal
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f32_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | f32_exp | (m << 13))
        }
    } else if exp == 31 {
        // inf / nan
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        let f32_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f32_exp | (frac << 13))
    }
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn parse_direction_layer(name: &str) -> Option<i32> {
    let rest = name.strip_prefix("direction.")?;
    rest.parse::<i32>().ok()
}

pub fn parse_gguf_cvec(path: &str) -> Result<SenseVector, String> {
    let mut f = File::open(path).map_err(|e| format!("Failed to open '{}': {}", path, e))?;
    parse_gguf_cvec_reader(&mut f, path)
}

pub fn parse_gguf_cvec_reader<R: Read + Seek>(r: &mut R, source_label: &str) -> Result<SenseVector, String> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err(format!("'{}' is not a valid GGUF file", source_label));
    }

    let version = read_u32(r).map_err(|e| e.to_string())?;
    if version < 2 || version > 3 {
        return Err(format!("Unsupported GGUF version {} in '{}'", version, source_label));
    }

    let n_tensors = read_u64(r).map_err(|e| e.to_string())?;
    let n_kv = read_u64(r).map_err(|e| e.to_string())?;

    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    let mut meta_name: Option<String> = None;
    let mut recommended_il_start: Option<i32> = None;
    let mut recommended_il_end: Option<i32> = None;

    for _ in 0..n_kv {
        let key = read_gguf_string(r).map_err(|e| e.to_string())?;
        let vtype = read_u32(r).map_err(|e| e.to_string())?;
        if key == "general.alignment" {
            let val = match vtype {
                GGUF_TYPE_UINT32 => read_u32(r).map_err(|e| e.to_string())? as u64,
                GGUF_TYPE_INT32 => read_i32(r).map_err(|e| e.to_string())?.max(1) as u64,
                GGUF_TYPE_UINT64 => read_u64(r).map_err(|e| e.to_string())?,
                _ => {
                    skip_gguf_value(r, vtype).map_err(|e| e.to_string())?;
                    GGUF_DEFAULT_ALIGNMENT
                }
            };
            if val > 0 {
                alignment = val;
            }
        } else if key == "sensory.name" && vtype == GGUF_TYPE_STRING {
            let val = read_gguf_string(r).map_err(|e| e.to_string())?;
            if !val.trim().is_empty() {
                meta_name = Some(val.trim().to_string());
            }
        } else if key == "sensory.recommended_il_start" {
            match vtype {
                GGUF_TYPE_INT32 => {
                    let v = read_i32(r).map_err(|e| e.to_string())?;
                    if v > 0 { recommended_il_start = Some(v); }
                }
                GGUF_TYPE_UINT32 => {
                    let v = read_u32(r).map_err(|e| e.to_string())? as i32;
                    if v > 0 { recommended_il_start = Some(v); }
                }
                _ => skip_gguf_value(r, vtype).map_err(|e| e.to_string())?,
            }
        } else if key == "sensory.recommended_il_end" {
            match vtype {
                GGUF_TYPE_INT32 => {
                    let v = read_i32(r).map_err(|e| e.to_string())?;
                    if v > 0 { recommended_il_end = Some(v); }
                }
                GGUF_TYPE_UINT32 => {
                    let v = read_u32(r).map_err(|e| e.to_string())? as i32;
                    if v > 0 { recommended_il_end = Some(v); }
                }
                _ => skip_gguf_value(r, vtype).map_err(|e| e.to_string())?,
            }
        } else {
            skip_gguf_value(r, vtype).map_err(|e| e.to_string())?;
        }
    }

    struct TensorInfo {
        name: String,
        n_dims: u32,
        n_elems: usize,
        ttype: u32,
        offset: u64,
    }

    let mut infos = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = read_gguf_string(r).map_err(|e| e.to_string())?;
        let n_dims = read_u32(r).map_err(|e| e.to_string())?;
        let mut n_elems = 1usize;
        for _ in 0..n_dims {
            let dim = read_u64(r).map_err(|e| e.to_string())? as usize;
            n_elems = n_elems.checked_mul(dim).ok_or_else(|| "Tensor dimension overflow".to_string())?;
        }
        let ttype = read_u32(r).map_err(|e| e.to_string())?;
        let offset = read_u64(r).map_err(|e| e.to_string())?;
        infos.push(TensorInfo {
            name,
            n_dims,
            n_elems,
            ttype,
            offset,
        });
    }

    let pos = r.stream_position().map_err(|e| e.to_string())?;
    let rem = pos % alignment;
    let data_start = if rem == 0 { pos } else { pos + (alignment - rem) };

    let mut n_embd: Option<usize> = None;
    let mut layers: HashMap<i32, Vec<f32>> = HashMap::new();
    let mut min_layer = i32::MAX;
    let mut max_layer = i32::MIN;

    for info in infos {
        let Some(layer_idx) = parse_direction_layer(&info.name) else {
            continue;
        };

        if layer_idx <= 0 {
            return Err(format!(
                "Invalid direction tensor layer index {} in '{}' (llama.cpp cvec layers start at 1)",
                layer_idx, source_label
            ));
        }

        if info.n_dims != 1 || info.n_elems == 0 {
            return Err(format!(
                "Tensor '{}' in '{}' must be 1D non-empty (got {} dims, {} elems)",
                info.name, source_label, info.n_dims, info.n_elems
            ));
        }

        match n_embd {
            None => n_embd = Some(info.n_elems),
            Some(expected) if expected != info.n_elems => {
                return Err(format!(
                    "Tensor '{}' length {} does not match previous n_embd {}",
                    info.name, info.n_elems, expected
                ));
            }
            _ => {}
        }

        r.seek(SeekFrom::Start(data_start + info.offset))
            .map_err(|e| e.to_string())?;

        let floats: Vec<f32> = match info.ttype {
            GGML_TYPE_F32 => {
                let mut raw = vec![0u8; info.n_elems * 4];
                r.read_exact(&mut raw).map_err(|e| e.to_string())?;
                raw.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect()
            }
            GGML_TYPE_F16 => {
                let mut raw = vec![0u8; info.n_elems * 2];
                r.read_exact(&mut raw).map_err(|e| e.to_string())?;
                raw.chunks_exact(2)
                    .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                    .collect()
            }
            GGML_TYPE_BF16 => {
                let mut raw = vec![0u8; info.n_elems * 2];
                r.read_exact(&mut raw).map_err(|e| e.to_string())?;
                raw.chunks_exact(2)
                    .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                    .collect()
            }
            other => {
                return Err(format!(
                    "Unsupported ggml_type {} for tensor '{}' in '{}' (expected F32/F16/BF16)",
                    other, info.name, source_label
                ));
            }
        };

        min_layer = min_layer.min(layer_idx);
        max_layer = max_layer.max(layer_idx);

        // Sum duplicates for the same layer, matching llama.cpp common_control_vector_load_one
        layers
            .entry(layer_idx)
            .and_modify(|dst| {
                for (d, s) in dst.iter_mut().zip(floats.iter()) {
                    *d += *s;
                }
            })
            .or_insert(floats);
    }

    let Some(n_embd) = n_embd else {
        return Err(format!("No direction.<layer> tensors found in '{}'", source_label));
    };

    Ok(SenseVector {
        path: source_label.to_string(),
        n_embd,
        layers,
        min_layer,
        max_layer,
        meta_name,
        recommended_il_start,
        recommended_il_end,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_test_gguf(
        alignment: Option<u32>,
        tensors: &[(&str, u32, &[u8], usize)],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let n_kv = if alignment.is_some() { 2u64 } else { 1u64 };
        buf.extend_from_slice(&n_kv.to_le_bytes());

        // Dummy string KV
        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        write_gguf_str(&mut buf, "gemma4");

        let align = alignment.unwrap_or(32) as usize;
        if let Some(a) = alignment {
            write_gguf_str(&mut buf, "general.alignment");
            buf.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
            buf.extend_from_slice(&a.to_le_bytes());
        }

        // Compute tensor data offsets
        let mut data_blob = Vec::new();
        let mut offsets = Vec::new();
        for &(_, _, raw, _) in tensors {
            let rem = data_blob.len() % align;
            if rem != 0 {
                data_blob.resize(data_blob.len() + (align - rem), 0);
            }
            offsets.push(data_blob.len() as u64);
            data_blob.extend_from_slice(raw);
        }

        for (i, &(name, ttype, _, n_elems)) in tensors.iter().enumerate() {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
            buf.extend_from_slice(&(n_elems as u64).to_le_bytes());
            buf.extend_from_slice(&ttype.to_le_bytes());
            buf.extend_from_slice(&offsets[i].to_le_bytes());
        }

        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), 0);
        }
        buf.extend_from_slice(&data_blob);
        buf
    }

    #[test]
    fn parses_f32_and_custom_alignment() {
        let v2: Vec<u8> = [1.0f32, -2.5, 3.25, 0.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let v5: Vec<u8> = [0.5f32, 0.25, -0.75, 4.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();

        let bytes = build_test_gguf(
            Some(64),
            &[
                ("direction.2", GGML_TYPE_F32, &v2, 4),
                ("direction.5", GGML_TYPE_F32, &v5, 4),
            ],
        );
        let mut cur = Cursor::new(bytes);
        let sv = parse_gguf_cvec_reader(&mut cur, "mem.gguf").unwrap();
        assert_eq!(sv.n_embd, 4);
        assert_eq!(sv.min_layer, 2);
        assert_eq!(sv.max_layer, 5);
        assert_eq!(sv.layers.len(), 2);
        assert_eq!(sv.layers[&2], vec![1.0, -2.5, 3.25, 0.0]);
        assert_eq!(sv.layers[&5], vec![0.5, 0.25, -0.75, 4.0]);
        assert!(!sv.layers.contains_key(&3));
    }

    #[test]
    fn parses_f16_and_bf16() {
        // f16: 1.0 = 0x3C00, -2.0 = 0xC000
        let f16_raw: Vec<u8> = [0x3C00u16, 0xC000u16]
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect();
        // bf16: 1.5 = 0x3FC0, -0.5 = 0xBF00
        let bf16_raw: Vec<u8> = [0x3FC0u16, 0xBF00u16]
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect();

        let bytes = build_test_gguf(
            None,
            &[
                ("direction.1", GGML_TYPE_F16, &f16_raw, 2),
                ("direction.2", GGML_TYPE_BF16, &bf16_raw, 2),
            ],
        );
        let mut cur = Cursor::new(bytes);
        let sv = parse_gguf_cvec_reader(&mut cur, "half.gguf").unwrap();
        assert_eq!(sv.layers[&1], vec![1.0, -2.0]);
        assert_eq!(sv.layers[&2], vec![1.5, -0.5]);
    }

    #[test]
    fn rejects_layer_zero() {
        let v: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        let bytes = build_test_gguf(None, &[("direction.0", GGML_TYPE_F32, &v, 2)]);
        let mut cur = Cursor::new(bytes);
        assert!(parse_gguf_cvec_reader(&mut cur, "bad.gguf").is_err());
    }
}
