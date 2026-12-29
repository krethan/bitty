//! Packed quantized checkpoint save/load (`BITTYQNT1`).
//!
//! The file is self-contained: architecture config, quantization config, exact
//! chunk-major packed ternary/Q4/binary weight bytes, scales, optional outlier
//! maps, and the unquantized tensors (embeddings, norms, biases, `lm_head`).
//! Load reconstructs [`BitLinear`] / [`BitTransformerLayer`] from those buffers
//! with no FP32 re-quantization and no layout repack, so AVX2 prefill/decode
//! kernels see the same `data[q * n + j]` layout produced at quantize time.
//!
//! Version 3 writes 64-byte-aligned tensor payloads so [`Model::load_quantized`]
//! can mmap the file and keep packed `u8`/`i8` weights plus aligned F16/F32
//! buffers as zero-copy slices. Versions 1 and 2 still load: `u8`/`i8` payloads
//! map directly, and unaligned `u16`/`f32` arrays fall back to an owned copy.
//! Slice casts are never performed on unaligned pointers.

use crate::bitlinear::BitLinear;
use crate::bittransformer::{BitAttention, BitTransformerLayer};
use crate::config::ModelConfig;
use crate::embed_quant::{CompressedMatrix, EmbedDType};
use crate::kv_cache::{q8_n_blocks, Q8_BLOCK};
use crate::layers::{Embedding, Linear, NormKind, RmsNorm};
use crate::model::Model;
use bitllm_quantization::{
    ByteStorage, F32Storage, I8Storage, OutlierMap, QuantConfig, QuantScheme, QuantizedTensor,
    ScaleMode, U16Storage,
};
use bitllm_tensor::Tensor;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Arc;

/// Magic header of the packed quantized checkpoint format.
pub const PACKED_MAGIC: &[u8] = b"BITTYQNT1\n";
/// Format version for FP32 embeddings / `lm_head` without payload padding.
pub const PACKED_VERSION: u32 = 1;
/// Format version used when embeddings or `lm_head` are stored as F16 or Q8.
pub const PACKED_VERSION_V2: u32 = 2;
/// Format version with 64-byte-aligned tensor payloads for mmap zero-copy.
pub const PACKED_VERSION_V3: u32 = 3;
/// Payload alignment written by version 3 checkpoints.
pub const PACKED_PAYLOAD_ALIGN: usize = 64;
/// Default file extension for packed quantized checkpoints.
pub const PACKED_EXTENSION: &str = "bittyq";

const MAX_HEADER_BYTES: u32 = 16 * 1024 * 1024;
const MAX_TENSORS: u32 = 100_000;
const MAX_NAME_BYTES: u16 = 256;
const MAX_NDIM: u8 = 4;

const KIND_F32: u8 = 1;
const KIND_PACKED: u8 = 2;
const KIND_F16: u8 = 3;
const KIND_Q8: u8 = 4;

/// Header metadata persisted as JSON after the magic/version prefix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedCheckpointHeader {
    pub config: ModelConfig,
    pub quant: QuantConfig,
    pub tied_embeddings: bool,
    pub lm_head_quantized: bool,
    pub num_layers: usize,
    /// Token embedding dtype: `fp32` (v1 default), `f16`, or `q8`.
    #[serde(default = "default_fp32_dtype")]
    pub embed_dtype: String,
    /// Untied `lm_head` dtype. Tied checkpoints reuse `embed_dtype`.
    #[serde(default = "default_fp32_dtype")]
    pub lm_head_dtype: String,
}

fn default_fp32_dtype() -> String {
    "fp32".to_string()
}

/// Detect a packed quantized checkpoint by magic bytes, independent of extension.
pub fn is_packed_quantized_checkpoint(path: &Path) -> io::Result<bool> {
    let mut f = fs::File::open(path)?;
    let mut magic = [0u8; 10];
    match f.read_exact(&mut magic) {
        Ok(()) => Ok(magic == PACKED_MAGIC),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

/// Read the packed-checkpoint version and JSON header without loading tensors.
pub fn peek_packed_header(path: &Path) -> io::Result<(u32, PackedCheckpointHeader)> {
    let mut f = fs::File::open(path)?;
    let mut magic = [0u8; 10];
    f.read_exact(&mut magic)?;
    if magic != PACKED_MAGIC {
        return Err(invalid("not a bitty packed quantized checkpoint"));
    }
    let mut ver = [0u8; 4];
    f.read_exact(&mut ver)?;
    let version = u32::from_le_bytes(ver);
    if !supported_packed_version(version) {
        return Err(invalid(format!(
            "unsupported packed checkpoint version {version}"
        )));
    }
    let mut len_buf = [0u8; 4];
    f.read_exact(&mut len_buf)?;
    let header_len = u32::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(invalid(format!(
            "invalid checkpoint header length {header_len}"
        )));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes)?;
    let header: PackedCheckpointHeader = serde_json::from_slice(&header_bytes)
        .map_err(|e| invalid(format!("invalid checkpoint header JSON: {e}")))?;
    Ok((version, header))
}

/// Detect GGUF by the `GGUF` magic.
pub fn is_gguf_file(path: &Path) -> io::Result<bool> {
    let mut f = fs::File::open(path)?;
    let mut magic = [0u8; 4];
    match f.read_exact(&mut magic) {
        Ok(()) => Ok(&magic == b"GGUF"),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn scheme_code(scheme: QuantScheme) -> u8 {
    match scheme {
        QuantScheme::Ternary => 1,
        QuantScheme::Binary => 2,
        QuantScheme::Q4 => 3,
    }
}

fn scheme_from_code(code: u8) -> io::Result<QuantScheme> {
    match code {
        1 => Ok(QuantScheme::Ternary),
        2 => Ok(QuantScheme::Binary),
        3 => Ok(QuantScheme::Q4),
        other => Err(invalid(format!("unknown quantization scheme code {other}"))),
    }
}

fn scale_mode_code(mode: ScaleMode) -> u8 {
    match mode {
        ScaleMode::AbsMax => 0,
        ScaleMode::MeanAbs => 1,
    }
}

fn scale_mode_from_code(code: u8) -> io::Result<ScaleMode> {
    match code {
        0 => Ok(ScaleMode::AbsMax),
        1 => Ok(ScaleMode::MeanAbs),
        other => Err(invalid(format!("unknown scale mode code {other}"))),
    }
}

fn expected_packed_len(scheme: QuantScheme, n: usize, k: usize) -> io::Result<usize> {
    let cols = match scheme {
        QuantScheme::Ternary => k.div_ceil(4),
        QuantScheme::Q4 => k.div_ceil(2),
        QuantScheme::Binary => k.div_ceil(8),
    };
    n.checked_mul(cols)
        .ok_or_else(|| invalid("packed weight length overflow"))
}

fn expected_f32_nbytes(shape: &[usize]) -> io::Result<usize> {
    let mut n = 1usize;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| invalid("tensor element count overflow"))?;
    }
    n.checked_mul(4)
        .ok_or_else(|| invalid("tensor byte length overflow"))
}

struct Writer<W: Write> {
    inner: W,
    pos: usize,
    payload_align: usize,
}

impl<W: Write> Writer<W> {
    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.inner.write_all(buf)?;
        self.pos += buf.len();
        Ok(())
    }

    fn pad_payload(&mut self) -> io::Result<()> {
        if self.payload_align <= 1 {
            return Ok(());
        }
        let pad = (self.payload_align - (self.pos % self.payload_align)) % self.payload_align;
        if pad > 0 {
            self.write_all(&vec![0u8; pad])?;
        }
        Ok(())
    }

    fn u8(&mut self, v: u8) -> io::Result<()> {
        self.write_all(&[v])
    }

    fn u16(&mut self, v: u16) -> io::Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn u32(&mut self, v: u32) -> io::Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn u64(&mut self, v: u64) -> io::Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn f32(&mut self, v: f32) -> io::Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn f64(&mut self, v: f64) -> io::Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn name(&mut self, name: &str) -> io::Result<()> {
        let bytes = name.as_bytes();
        if bytes.len() > MAX_NAME_BYTES as usize {
            return Err(invalid(format!("tensor name too long: {name}")));
        }
        self.u16(bytes.len() as u16)?;
        self.write_all(bytes)
    }

    fn u16_slice(&mut self, data: &[u16]) -> io::Result<()> {
        let mut buf = [0u8; 4096 * 2];
        for chunk in data.chunks(4096) {
            for (i, v) in chunk.iter().enumerate() {
                buf[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
            self.write_all(&buf[..chunk.len() * 2])?;
        }
        Ok(())
    }

    fn i8_slice(&mut self, data: &[i8]) -> io::Result<()> {
        let bytes: Vec<u8> = data.iter().map(|&v| v as u8).collect();
        self.write_all(&bytes)
    }

    fn f32_slice(&mut self, data: &[f32]) -> io::Result<()> {
        let mut buf = [0u8; 4096 * 4];
        for chunk in data.chunks(4096) {
            for (i, v) in chunk.iter().enumerate() {
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            self.write_all(&buf[..chunk.len() * 4])?;
        }
        Ok(())
    }

    fn u32_slice(&mut self, data: &[u32]) -> io::Result<()> {
        let mut buf = [0u8; 4096 * 4];
        for chunk in data.chunks(4096) {
            for (i, v) in chunk.iter().enumerate() {
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            self.write_all(&buf[..chunk.len() * 4])?;
        }
        Ok(())
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    payload_align: usize,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "truncated packed checkpoint: need {n} bytes, {} remain",
                    self.remaining()
                ),
            ));
        }
        let start = self.pos;
        self.pos += n;
        Ok(&self.data[start..self.pos])
    }

    fn skip_payload_align(&mut self) -> io::Result<()> {
        if self.payload_align <= 1 {
            return Ok(());
        }
        let pad = (self.payload_align - (self.pos % self.payload_align)) % self.payload_align;
        if pad == 0 {
            return Ok(());
        }
        let bytes = self.take(pad)?;
        if bytes.iter().any(|&b| b != 0) {
            return Err(invalid("non-zero packed checkpoint alignment padding"));
        }
        Ok(())
    }

    fn take_payload(&mut self, n: usize) -> io::Result<(usize, &'a [u8])> {
        self.skip_payload_align()?;
        let start = self.pos;
        let bytes = self.take(n)?;
        Ok((start, bytes))
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> io::Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32(&mut self) -> io::Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f64(&mut self) -> io::Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn name(&mut self) -> io::Result<String> {
        let len = self.u16()?;
        if len == 0 || len > MAX_NAME_BYTES {
            return Err(invalid(format!("invalid tensor name length {len}")));
        }
        let bytes = self.take(len as usize)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| invalid("tensor name is not valid UTF-8"))
    }

    fn f32_vec(&mut self, n: usize) -> io::Result<Vec<f32>> {
        Ok(self.f32_storage(n, None)?.to_vec())
    }

    fn u32_vec(&mut self, n: usize) -> io::Result<Vec<u32>> {
        let nbytes = n
            .checked_mul(4)
            .ok_or_else(|| invalid("u32 vector length overflow"))?;
        self.skip_payload_align()?;
        let bytes = self.take(nbytes)?;
        let mut out = Vec::with_capacity(n);
        for chunk in bytes.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    fn f32_storage(&mut self, n: usize, mmap: Option<&Arc<Mmap>>) -> io::Result<F32Storage> {
        let nbytes = n
            .checked_mul(4)
            .ok_or_else(|| invalid("f32 vector length overflow"))?;
        let (start, bytes) = self.take_payload(nbytes)?;
        if let Some(mmap) = mmap {
            if let Some(mapped) = F32Storage::mapped(Arc::clone(mmap), start..start + nbytes) {
                return Ok(mapped);
            }
        }
        F32Storage::from_le_bytes(bytes).ok_or_else(|| invalid("invalid f32 payload length"))
    }

    fn u16_storage(&mut self, n: usize, mmap: Option<&Arc<Mmap>>) -> io::Result<U16Storage> {
        let nbytes = n
            .checked_mul(2)
            .ok_or_else(|| invalid("f16 vector length overflow"))?;
        let (start, bytes) = self.take_payload(nbytes)?;
        if let Some(mmap) = mmap {
            if let Some(mapped) = U16Storage::mapped(Arc::clone(mmap), start..start + nbytes) {
                return Ok(mapped);
            }
        }
        U16Storage::from_le_bytes(bytes).ok_or_else(|| invalid("invalid f16 payload length"))
    }

    fn i8_storage(&mut self, n: usize, mmap: Option<&Arc<Mmap>>) -> io::Result<I8Storage> {
        let (start, bytes) = self.take_payload(n)?;
        if let Some(mmap) = mmap {
            if let Some(mapped) = I8Storage::mapped(Arc::clone(mmap), start..start + n) {
                return Ok(mapped);
            }
        }
        Ok(I8Storage::from_bytes(bytes))
    }

    fn u8_storage(&mut self, n: usize, mmap: Option<&Arc<Mmap>>) -> io::Result<ByteStorage> {
        let (start, bytes) = self.take_payload(n)?;
        if let Some(mmap) = mmap {
            if let Some(mapped) = ByteStorage::mapped(Arc::clone(mmap), start..start + n) {
                return Ok(mapped);
            }
        }
        Ok(ByteStorage::from(bytes.to_vec()))
    }
}

enum SavedTensor {
    F32 {
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    Packed(SavedPacked),
    F16 {
        shape: Vec<usize>,
        data: U16Storage,
    },
    Q8 {
        shape: Vec<usize>,
        data: I8Storage,
        scales: F32Storage,
    },
}

struct SavedPacked {
    n: usize,
    k: usize,
    config: QuantConfig,
    data: ByteStorage,
    scales: Vec<f32>,
    outliers: Option<OutlierMap>,
    bias: Option<Vec<f32>>,
    a8: bool,
}

fn payload_align_for_version(version: u32) -> usize {
    if version >= PACKED_VERSION_V3 {
        PACKED_PAYLOAD_ALIGN
    } else {
        0
    }
}

fn supported_packed_version(version: u32) -> bool {
    version == PACKED_VERSION || version == PACKED_VERSION_V2 || version == PACKED_VERSION_V3
}

fn expected_f16_nbytes(shape: &[usize]) -> io::Result<usize> {
    let mut n = 1usize;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| invalid("tensor element count overflow"))?;
    }
    n.checked_mul(2)
        .ok_or_else(|| invalid("f16 tensor byte length overflow"))
}

fn expected_q8_nbytes(rows: usize, cols: usize) -> io::Result<(usize, usize, usize)> {
    let n_blocks = q8_n_blocks(cols);
    let n_scales = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| invalid("q8 scale count overflow"))?;
    let n_data = rows
        .checked_mul(cols)
        .ok_or_else(|| invalid("q8 payload length overflow"))?;
    let nbytes = n_scales
        .checked_mul(4)
        .and_then(|s| s.checked_add(n_data))
        .ok_or_else(|| invalid("q8 tensor byte length overflow"))?;
    Ok((n_scales, n_data, nbytes))
}

fn write_shape<W: Write>(w: &mut Writer<W>, name: &str, shape: &[usize]) -> io::Result<()> {
    if shape.len() > MAX_NDIM as usize {
        return Err(invalid(format!(
            "tensor {name} has rank {}, max {MAX_NDIM}",
            shape.len()
        )));
    }
    w.u8(shape.len() as u8)?;
    for &d in shape {
        w.u32(d as u32)?;
    }
    Ok(())
}

fn write_f16_matrix<W: Write>(
    w: &mut Writer<W>,
    name: &str,
    table: &CompressedMatrix,
) -> io::Result<()> {
    if table.dtype != EmbedDType::F16 {
        return Err(invalid(format!("tensor {name} is not f16")));
    }
    w.name(name)?;
    w.u8(KIND_F16)?;
    let shape = [table.rows, table.cols];
    write_shape(w, name, &shape)?;
    let nbytes = expected_f16_nbytes(&shape)?;
    if table.f16_bits().len() * 2 != nbytes {
        return Err(invalid(format!(
            "tensor {name} f16 length {} does not match shape {:?}",
            table.f16_bits().len(),
            shape
        )));
    }
    w.u64(nbytes as u64)?;
    w.pad_payload()?;
    w.u16_slice(table.f16_bits())
}

fn write_q8_matrix<W: Write>(
    w: &mut Writer<W>,
    name: &str,
    table: &CompressedMatrix,
) -> io::Result<()> {
    if table.dtype != EmbedDType::Q8 {
        return Err(invalid(format!("tensor {name} is not q8")));
    }
    w.name(name)?;
    w.u8(KIND_Q8)?;
    let shape = [table.rows, table.cols];
    write_shape(w, name, &shape)?;
    w.u32(Q8_BLOCK as u32)?;
    let (n_scales, n_data, nbytes) = expected_q8_nbytes(table.rows, table.cols)?;
    if table.q8_scales().len() != n_scales || table.q8_data().len() != n_data {
        return Err(invalid(format!(
            "tensor {name} q8 payload does not match shape {:?}",
            shape
        )));
    }
    w.u64(nbytes as u64)?;
    w.pad_payload()?;
    w.f32_slice(table.q8_scales())?;
    w.pad_payload()?;
    w.i8_slice(table.q8_data())
}

fn write_embed_table<W: Write>(
    w: &mut Writer<W>,
    name: &str,
    embedding: &Embedding,
) -> io::Result<()> {
    if let Some(ref table) = embedding.compressed {
        match table.dtype {
            EmbedDType::F16 => write_f16_matrix(w, name, table),
            EmbedDType::Q8 => write_q8_matrix(w, name, table),
            EmbedDType::Q4 => {
                let q8 = table.transcode(EmbedDType::Q8);
                write_q8_matrix(w, name, &q8)
            }
            EmbedDType::Fp32 => Err(invalid("compressed embedding marked fp32")),
        }
    } else {
        write_f32_tensor(w, name, &embedding.weight)
    }
}

fn write_lm_head_weight<W: Write>(w: &mut Writer<W>, model: &Model) -> io::Result<()> {
    if let Some(ref table) = model.lm_head_c {
        match table.dtype {
            EmbedDType::F16 => write_f16_matrix(w, "lm_head.weight", table),
            EmbedDType::Q8 => write_q8_matrix(w, "lm_head.weight", table),
            EmbedDType::Q4 => {
                let q8 = table.transcode(EmbedDType::Q8);
                write_q8_matrix(w, "lm_head.weight", &q8)
            }
            EmbedDType::Fp32 => Err(invalid("compressed lm_head marked fp32")),
        }
    } else {
        write_f32_tensor(w, "lm_head.weight", &model.lm_head.weight)
    }
}

fn write_f32_tensor<W: Write>(w: &mut Writer<W>, name: &str, t: &Tensor) -> io::Result<()> {
    w.name(name)?;
    w.u8(KIND_F32)?;
    let shape = t.shape();
    if shape.len() > MAX_NDIM as usize {
        return Err(invalid(format!(
            "tensor {name} has rank {}, max {MAX_NDIM}",
            shape.len()
        )));
    }
    w.u8(shape.len() as u8)?;
    for &d in shape {
        w.u32(d as u32)?;
    }
    let data = t.as_f32_slice();
    let nbytes = expected_f32_nbytes(shape)?;
    if data.len() * 4 != nbytes {
        return Err(invalid(format!(
            "tensor {name} f32 length {} does not match shape {:?}",
            data.len(),
            shape
        )));
    }
    w.u64(nbytes as u64)?;
    w.pad_payload()?;
    w.f32_slice(data)
}

fn write_opt_f32<W: Write>(
    w: &mut Writer<W>,
    name: &str,
    t: &Option<Tensor>,
    count: &mut u32,
) -> io::Result<()> {
    if let Some(t) = t {
        write_f32_tensor(w, name, t)?;
        *count += 1;
    }
    Ok(())
}

fn write_norm<W: Write>(
    w: &mut Writer<W>,
    prefix: &str,
    n: &RmsNorm,
    count: &mut u32,
) -> io::Result<()> {
    write_f32_tensor(w, &format!("{prefix}.weight"), &n.weight)?;
    *count += 1;
    write_opt_f32(w, &format!("{prefix}.bias"), &n.bias, count)
}

fn write_packed<W: Write>(
    w: &mut Writer<W>,
    name: &str,
    lin: &BitLinear,
    count: &mut u32,
) -> io::Result<()> {
    let q = &lin.weight_q;
    if q.shape.len() != 2 {
        return Err(invalid(format!(
            "packed tensor {name} must be 2-D, got {:?}",
            q.shape
        )));
    }
    let n = q.shape[0];
    let k = q.shape[1];
    let expect = expected_packed_len(q.config.scheme, n, k)?;
    let raw_data = q.canonical_data();
    if raw_data.len() != expect {
        return Err(invalid(format!(
            "packed tensor {name} data length {} != expected {expect} for shape [{n}, {k}]",
            raw_data.len()
        )));
    }

    w.name(name)?;
    w.u8(KIND_PACKED)?;
    w.u32(n as u32)?;
    w.u32(k as u32)?;
    w.u8(scheme_code(q.config.scheme))?;
    w.f64(q.config.outlier_frac)?;
    w.u32(q.config.group_size as u32)?;
    w.u8(u8::from(lin.a8))?;
    w.f32(q.config.zero_threshold)?;
    w.u8(scale_mode_code(q.config.scale_mode))?;
    w.u64(raw_data.len() as u64)?;
    w.pad_payload()?;
    w.write_all(&raw_data)?;
    w.u32(q.scales.len() as u32)?;
    w.pad_payload()?;
    w.f32_slice(&q.scales)?;
    match &q.outliers {
        Some(o) => {
            if o.indices.len() != o.values.len() {
                return Err(invalid(format!(
                    "packed tensor {name} outlier index/value length mismatch"
                )));
            }
            w.u32(o.indices.len() as u32)?;
            w.pad_payload()?;
            w.u32_slice(&o.indices)?;
            w.pad_payload()?;
            w.f32_slice(&o.values)?;
        }
        None => w.u32(0)?,
    }
    match &lin.bias {
        Some(b) => {
            w.u8(1)?;
            let data = b.as_f32_slice();
            w.u32(data.len() as u32)?;
            w.pad_payload()?;
            w.f32_slice(data)?;
        }
        None => w.u8(0)?,
    }
    *count += 1;
    Ok(())
}

fn count_norm(n: &RmsNorm) -> u32 {
    1 + u32::from(n.bias.is_some())
}

fn count_opt(t: &Option<Tensor>) -> u32 {
    u32::from(t.is_some())
}

fn count_model_tensors(model: &Model) -> io::Result<u32> {
    let layers = model
        .bit_layers
        .as_ref()
        .ok_or_else(|| invalid("save_quantized requires a packed quantized model"))?;
    // Packed projection records store bias inline, so only f32 tensors and
    // packed matrices are counted here.
    let mut n = 2; // embed + final norm.weight
    n += count_opt(&model.norm.bias);
    n += count_opt(&model.pos_embedding);
    if model.lm_head_q.is_some() {
        n += 1;
    } else if !model.config.tie_word_embeddings {
        n += 1;
        n += count_opt(&model.lm_head.bias);
    } else {
        n += count_opt(&model.lm_head.bias);
    }
    for layer in layers {
        n += 7; // q,k,v,o,up,gate,down packed
        n += count_norm(&layer.attn_norm);
        n += count_norm(&layer.ffn_norm);
        if let Some(ref p) = layer.post_attn_norm {
            n += count_norm(p);
        }
        if let Some(ref p) = layer.post_ffn_norm {
            n += count_norm(p);
        }
        if let Some(ref p) = layer.ffn_sub_norm {
            n += count_norm(p);
        }
        if let Some(ref p) = layer.attention.q_norm {
            n += count_norm(p);
        }
        if let Some(ref p) = layer.attention.k_norm {
            n += count_norm(p);
        }
        if let Some(ref p) = layer.attention.attn_sub_norm {
            n += count_norm(p);
        }
    }
    Ok(n)
}

fn read_shape(r: &mut Reader<'_>) -> io::Result<Vec<usize>> {
    let ndim = r.u8()?;
    if ndim == 0 || ndim > MAX_NDIM {
        return Err(invalid(format!("invalid tensor rank {ndim}")));
    }
    let mut shape = Vec::with_capacity(ndim as usize);
    for _ in 0..ndim {
        shape.push(r.u32()? as usize);
    }
    Ok(shape)
}

fn read_f16_tensor(
    r: &mut Reader<'_>,
    mmap: Option<&Arc<Mmap>>,
) -> io::Result<(Vec<usize>, U16Storage)> {
    let shape = read_shape(r)?;
    let nbytes = r.u64()? as usize;
    let expect = expected_f16_nbytes(&shape)?;
    if nbytes != expect {
        return Err(invalid(format!(
            "f16 tensor byte length {nbytes} != expected {expect} for shape {shape:?}"
        )));
    }
    let data = r.u16_storage(nbytes / 2, mmap)?;
    Ok((shape, data))
}

fn read_q8_tensor(
    r: &mut Reader<'_>,
    mmap: Option<&Arc<Mmap>>,
) -> io::Result<(Vec<usize>, I8Storage, F32Storage)> {
    let shape = read_shape(r)?;
    if shape.len() != 2 {
        return Err(invalid(format!(
            "q8 tensor must be 2-D, got rank {}",
            shape.len()
        )));
    }
    let rows = shape[0];
    let cols = shape[1];
    if rows == 0 || cols == 0 {
        return Err(invalid(format!(
            "q8 tensor has empty shape [{rows}, {cols}]"
        )));
    }
    let block = r.u32()? as usize;
    if block != Q8_BLOCK {
        return Err(invalid(format!(
            "unsupported q8 block size {block} (expected {Q8_BLOCK})"
        )));
    }
    let nbytes = r.u64()? as usize;
    let (n_scales, n_data, expect) = expected_q8_nbytes(rows, cols)?;
    if nbytes != expect {
        return Err(invalid(format!(
            "q8 tensor byte length {nbytes} != expected {expect} for shape {shape:?}"
        )));
    }
    let scales = r.f32_storage(n_scales, mmap)?;
    for (i, &s) in scales.iter().enumerate() {
        if !s.is_finite() || s < 0.0 {
            return Err(invalid(format!("invalid q8 scale {s} at index {i}")));
        }
    }
    let data = r.i8_storage(n_data, mmap)?;
    Ok((shape, data, scales))
}

fn read_f32_tensor(r: &mut Reader<'_>) -> io::Result<(Vec<usize>, Vec<f32>)> {
    let ndim = r.u8()?;
    if ndim == 0 || ndim > MAX_NDIM {
        return Err(invalid(format!("invalid tensor rank {ndim}")));
    }
    let mut shape = Vec::with_capacity(ndim as usize);
    for _ in 0..ndim {
        shape.push(r.u32()? as usize);
    }
    let nbytes = r.u64()? as usize;
    let expect = expected_f32_nbytes(&shape)?;
    if nbytes != expect {
        return Err(invalid(format!(
            "f32 tensor byte length {nbytes} != expected {expect} for shape {shape:?}"
        )));
    }
    let data = r.f32_vec(nbytes / 4)?;
    Ok((shape, data))
}

fn read_packed(r: &mut Reader<'_>, mmap: Option<&Arc<Mmap>>) -> io::Result<SavedPacked> {
    let n = r.u32()? as usize;
    let k = r.u32()? as usize;
    if n == 0 || k == 0 {
        return Err(invalid(format!("packed tensor has empty shape [{n}, {k}]")));
    }
    let scheme = scheme_from_code(r.u8()?)?;
    let outlier_frac = r.f64()?;
    if !outlier_frac.is_finite() || !(0.0..1.0).contains(&outlier_frac) {
        return Err(invalid(format!("invalid outlier_frac {outlier_frac}")));
    }
    let group_size = r.u32()? as usize;
    let a8 = r.u8()? != 0;
    let zero_threshold = r.f32()?;
    if !zero_threshold.is_finite() || zero_threshold < 0.0 {
        return Err(invalid(format!("invalid zero_threshold {zero_threshold}")));
    }
    let scale_mode = scale_mode_from_code(r.u8()?)?;
    let data_len = r.u64()? as usize;
    let expect = expected_packed_len(scheme, n, k)?;
    if data_len != expect {
        return Err(invalid(format!(
            "packed data length {data_len} != expected {expect} for shape [{n}, {k}] scheme {scheme:?}"
        )));
    }
    let data = r.u8_storage(data_len, mmap)?;
    let n_scales = r.u32()? as usize;
    if n_scales == 0 {
        return Err(invalid("packed tensor has no scales"));
    }
    let scales = r.f32_vec(n_scales)?;
    let n_outliers = r.u32()? as usize;
    let outliers = if n_outliers == 0 {
        None
    } else {
        let indices = r.u32_vec(n_outliers)?;
        let values = r.f32_vec(n_outliers)?;
        let nk = n
            .checked_mul(k)
            .ok_or_else(|| invalid("packed shape overflow"))?;
        for &idx in &indices {
            if idx as usize >= nk {
                return Err(invalid(format!(
                    "outlier index {idx} out of range for shape [{n}, {k}]"
                )));
            }
        }
        Some(OutlierMap { indices, values })
    };
    let has_bias = r.u8()?;
    let bias = match has_bias {
        0 => None,
        1 => {
            let bias_len = r.u32()? as usize;
            if bias_len != n {
                return Err(invalid(format!(
                    "packed bias length {bias_len} != output dim {n}"
                )));
            }
            Some(r.f32_vec(bias_len)?)
        }
        other => return Err(invalid(format!("invalid bias flag {other}"))),
    };
    Ok(SavedPacked {
        n,
        k,
        config: QuantConfig {
            scheme,
            outlier_frac,
            group_size,
            a8,
            zero_threshold,
            scale_mode,
        },
        data,
        scales,
        outliers,
        bias,
        a8,
    })
}

fn tensor_from_f32(shape: Vec<usize>, data: Vec<f32>) -> io::Result<Tensor> {
    let expect: usize = shape.iter().product();
    if data.len() != expect {
        return Err(invalid(format!(
            "f32 payload length {} != shape product {expect}",
            data.len()
        )));
    }
    Ok(Tensor::from_slice(&data, &shape))
}

fn take_f32(map: &mut HashMap<String, SavedTensor>, name: &str) -> io::Result<Tensor> {
    match map.remove(name) {
        Some(SavedTensor::F32 { shape, data }) => tensor_from_f32(shape, data),
        Some(SavedTensor::Packed(_)) => {
            Err(invalid(format!("tensor {name} is packed, expected f32")))
        }
        Some(SavedTensor::F16 { .. }) => {
            Err(invalid(format!("tensor {name} is f16, expected f32")))
        }
        Some(SavedTensor::Q8 { .. }) => Err(invalid(format!("tensor {name} is q8, expected f32"))),
        None => Err(invalid(format!("missing tensor {name}"))),
    }
}

fn check_matrix_shape(shape: &[usize], rows: usize, cols: usize, name: &str) -> io::Result<()> {
    if shape != [rows, cols] {
        return Err(invalid(format!(
            "tensor {name} shape {shape:?} != expected [{rows}, {cols}]"
        )));
    }
    Ok(())
}

enum LoadedMatrix {
    F32(Tensor),
    Compressed(Arc<CompressedMatrix>),
}

fn take_matrix(
    map: &mut HashMap<String, SavedTensor>,
    name: &str,
    rows: usize,
    cols: usize,
) -> io::Result<LoadedMatrix> {
    match map.remove(name) {
        Some(SavedTensor::F32 { shape, data }) => {
            check_matrix_shape(&shape, rows, cols, name)?;
            Ok(LoadedMatrix::F32(tensor_from_f32(shape, data)?))
        }
        Some(SavedTensor::F16 { shape, data }) => {
            check_matrix_shape(&shape, rows, cols, name)?;
            if data.len() != rows * cols {
                return Err(invalid(format!(
                    "f16 tensor {name} length {} != {}",
                    data.len(),
                    rows * cols
                )));
            }
            Ok(LoadedMatrix::Compressed(Arc::new(
                CompressedMatrix::from_f16_storage(data, rows, cols),
            )))
        }
        Some(SavedTensor::Q8 {
            shape,
            data,
            scales,
        }) => {
            check_matrix_shape(&shape, rows, cols, name)?;
            let n_blocks = q8_n_blocks(cols);
            if data.len() != rows * cols || scales.len() != rows * n_blocks {
                return Err(invalid(format!(
                    "q8 tensor {name} payload mismatch for shape [{rows}, {cols}]"
                )));
            }
            Ok(LoadedMatrix::Compressed(Arc::new(
                CompressedMatrix::from_q8_storage(data, scales, rows, cols),
            )))
        }
        Some(SavedTensor::Packed(_)) => Err(invalid(format!(
            "tensor {name} is packed, expected f32/f16/q8 matrix"
        ))),
        None => Err(invalid(format!("missing tensor {name}"))),
    }
}

fn take_opt_f32(map: &mut HashMap<String, SavedTensor>, name: &str) -> io::Result<Option<Tensor>> {
    if map.contains_key(name) {
        Ok(Some(take_f32(map, name)?))
    } else {
        Ok(None)
    }
}

fn take_norm(
    map: &mut HashMap<String, SavedTensor>,
    prefix: &str,
    config: &ModelConfig,
) -> io::Result<RmsNorm> {
    let weight = take_f32(map, &format!("{prefix}.weight"))?;
    let bias = take_opt_f32(map, &format!("{prefix}.bias"))?;
    Ok(norm_from_parts(weight, bias, config))
}

fn take_opt_norm(
    map: &mut HashMap<String, SavedTensor>,
    prefix: &str,
    config: &ModelConfig,
    required: bool,
) -> io::Result<Option<RmsNorm>> {
    let key = format!("{prefix}.weight");
    if map.contains_key(&key) {
        Ok(Some(take_norm(map, prefix, config)?))
    } else if required {
        Err(invalid(format!("missing tensor {key}")))
    } else {
        Ok(None)
    }
}

fn norm_from_parts(weight: Tensor, bias: Option<Tensor>, config: &ModelConfig) -> RmsNorm {
    if config.uses_layer_norm() {
        RmsNorm::new_layer(weight, bias, config.norm_eps)
    } else if config.one_centered_norm {
        let mut n = RmsNorm::new_one_centered(weight, config.norm_eps);
        n.bias = bias;
        n
    } else {
        let mut n = RmsNorm::new(weight, config.norm_eps);
        n.bias = bias;
        n.kind = NormKind::Rms;
        n
    }
}

fn bitlinear_from_saved(p: SavedPacked) -> BitLinear {
    let n = p.n;
    let weight_q = QuantizedTensor {
        data: p.data,
        shape: vec![p.n, p.k],
        scales: p.scales.clone(),
        config: p.config,
        outliers: p.outliers,
        lut_packed: None,
    };
    let scale = if weight_q.scales.len() == 1 {
        Tensor::from_slice(&vec![weight_q.scales[0]; n], &[n])
    } else {
        Tensor::from_slice(&weight_q.scales, &[weight_q.scales.len()])
    };
    let bias = p.bias.map(|b| Tensor::from_slice(&b, &[n]));
    BitLinear {
        weight_q,
        scale,
        bias,
        a8: p.a8,
    }
}

fn take_packed(map: &mut HashMap<String, SavedTensor>, name: &str) -> io::Result<BitLinear> {
    match map.remove(name) {
        Some(SavedTensor::Packed(p)) => Ok(bitlinear_from_saved(p)),
        Some(SavedTensor::F32 { .. }) => {
            Err(invalid(format!("tensor {name} is f32, expected packed")))
        }
        Some(SavedTensor::F16 { .. }) => {
            Err(invalid(format!("tensor {name} is f16, expected packed")))
        }
        Some(SavedTensor::Q8 { .. }) => {
            Err(invalid(format!("tensor {name} is q8, expected packed")))
        }
        None => Err(invalid(format!("missing packed tensor {name}"))),
    }
}

fn check_shape(t: &Tensor, expect: &[usize], name: &str) -> io::Result<()> {
    if t.shape() != expect {
        return Err(invalid(format!(
            "tensor {name} shape {:?} != expected {expect:?}",
            t.shape()
        )));
    }
    Ok(())
}

fn check_packed_shape(lin: &BitLinear, n: usize, k: usize, name: &str) -> io::Result<()> {
    if lin.weight_q.shape != [n, k] {
        return Err(invalid(format!(
            "packed tensor {name} shape {:?} != expected [{n}, {k}]",
            lin.weight_q.shape
        )));
    }
    Ok(())
}

impl Model {
    /// Save a packed quantized checkpoint. The model must already be quantized
    /// (`bit_layers` present). Packed weight bytes are written in the same
    /// chunk-major layout the AVX2 kernels consume. New files use version 3
    /// with 64-byte-aligned payloads so mmap load can zero-copy F16/F32 arrays.
    pub fn save_quantized(&self, path: &Path) -> io::Result<()> {
        self.save_quantized_version(path, PACKED_VERSION_V3)
    }

    /// Save a packed checkpoint using an explicit `BITTYQNT1` version.
    ///
    /// Version 1 stores FP32 embeddings without payload padding. Version 2 adds
    /// F16/Q8 tables, still unpadded. Version 3 keeps the v2 tensor kinds and
    /// inserts 64-byte alignment padding before every payload.
    pub fn save_quantized_version(&self, path: &Path, version: u32) -> io::Result<()> {
        if !self.is_quantized() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "save_quantized requires a packed quantized model",
            ));
        }
        if !supported_packed_version(version) {
            return Err(invalid(format!(
                "unsupported packed checkpoint version {version}"
            )));
        }
        let compressed = self.embedding.compressed.is_some() || self.lm_head_c.is_some();
        if compressed && version == PACKED_VERSION {
            return Err(invalid(
                "f16/q8 embeddings require packed checkpoint version 2 or 3",
            ));
        }
        let layers = self.bit_layers.as_ref().unwrap();
        if layers.len() != self.config.num_layers {
            return Err(invalid(format!(
                "quantized layer count {} != config {}",
                layers.len(),
                self.config.num_layers
            )));
        }
        let quant = layers[0].attention.q_proj.weight_q.config.clone();
        let header = PackedCheckpointHeader {
            config: self.config.clone(),
            quant,
            tied_embeddings: self.config.tie_word_embeddings,
            lm_head_quantized: self.lm_head_q.is_some(),
            num_layers: layers.len(),
            embed_dtype: self.embed_dtype().as_str().to_string(),
            lm_head_dtype: if self.lm_head_q.is_some() {
                "packed".to_string()
            } else {
                self.lm_head_dtype().as_str().to_string()
            },
        };
        let header_json = serde_json::to_vec(&header)
            .map_err(|e| invalid(format!("failed to serialize checkpoint header: {e}")))?;
        if header_json.len() > MAX_HEADER_BYTES as usize {
            return Err(invalid("checkpoint header exceeds 16 MiB"));
        }

        let n_tensors = count_model_tensors(self)?;
        let mut w = Writer {
            inner: io::BufWriter::new(fs::File::create(path)?),
            pos: 0,
            payload_align: payload_align_for_version(version),
        };
        w.write_all(PACKED_MAGIC)?;
        w.u32(version)?;
        w.u32(header_json.len() as u32)?;
        w.write_all(&header_json)?;
        w.u32(n_tensors)?;

        let mut written = 0u32;
        write_embed_table(&mut w, "embed", &self.embedding)?;
        written += 1;
        write_opt_f32(&mut w, "pos_embed", &self.pos_embedding, &mut written)?;
        write_norm(&mut w, "norm", &self.norm, &mut written)?;

        if let Some(ref head) = self.lm_head_q {
            write_packed(&mut w, "lm_head", head, &mut written)?;
        } else if !self.config.tie_word_embeddings {
            write_lm_head_weight(&mut w, self)?;
            written += 1;
            write_opt_f32(&mut w, "lm_head.bias", &self.lm_head.bias, &mut written)?;
        } else {
            write_opt_f32(&mut w, "lm_head.bias", &self.lm_head.bias, &mut written)?;
        }

        for (i, layer) in layers.iter().enumerate() {
            let p = format!("layers.{i}");
            write_packed(
                &mut w,
                &format!("{p}.q_proj"),
                &layer.attention.q_proj,
                &mut written,
            )?;
            write_packed(
                &mut w,
                &format!("{p}.k_proj"),
                &layer.attention.k_proj,
                &mut written,
            )?;
            write_packed(
                &mut w,
                &format!("{p}.v_proj"),
                &layer.attention.v_proj,
                &mut written,
            )?;
            write_packed(
                &mut w,
                &format!("{p}.o_proj"),
                &layer.attention.o_proj,
                &mut written,
            )?;
            write_packed(&mut w, &format!("{p}.ffn_up"), &layer.ffn_up, &mut written)?;
            write_packed(
                &mut w,
                &format!("{p}.ffn_gate"),
                &layer.ffn_gate,
                &mut written,
            )?;
            write_packed(
                &mut w,
                &format!("{p}.ffn_down"),
                &layer.ffn_down,
                &mut written,
            )?;
            write_norm(
                &mut w,
                &format!("{p}.attn_norm"),
                &layer.attn_norm,
                &mut written,
            )?;
            write_norm(
                &mut w,
                &format!("{p}.ffn_norm"),
                &layer.ffn_norm,
                &mut written,
            )?;
            if let Some(ref n) = layer.post_attn_norm {
                write_norm(&mut w, &format!("{p}.post_attn_norm"), n, &mut written)?;
            }
            if let Some(ref n) = layer.post_ffn_norm {
                write_norm(&mut w, &format!("{p}.post_ffn_norm"), n, &mut written)?;
            }
            if let Some(ref n) = layer.ffn_sub_norm {
                write_norm(&mut w, &format!("{p}.ffn_sub_norm"), n, &mut written)?;
            }
            if let Some(ref n) = layer.attention.q_norm {
                write_norm(&mut w, &format!("{p}.q_norm"), n, &mut written)?;
            }
            if let Some(ref n) = layer.attention.k_norm {
                write_norm(&mut w, &format!("{p}.k_norm"), n, &mut written)?;
            }
            if let Some(ref n) = layer.attention.attn_sub_norm {
                write_norm(&mut w, &format!("{p}.attn_sub_norm"), n, &mut written)?;
            }
        }

        if written != n_tensors {
            return Err(invalid(format!(
                "internal tensor count mismatch: wrote {written}, expected {n_tensors}"
            )));
        }
        w.inner.flush()?;
        Ok(())
    }

    /// Load a packed quantized checkpoint written by [`Self::save_quantized`].
    /// Memory-maps the file and keeps packed weights plus compressed
    /// embedding/`lm_head` buffers as zero-copy slices when alignment allows.
    pub fn load_quantized(path: &Path) -> io::Result<Self> {
        Self::load_quantized_mmap(path)
    }

    /// Eagerly read a packed checkpoint onto the heap (no mmap).
    pub fn load_quantized_eager(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        Self::load_quantized_from_bytes(&bytes)
    }

    /// Memory-map a packed checkpoint and reconstruct the quantized model.
    ///
    /// The mapping is held for the lifetime of the returned [`Model`]. Do not
    /// mutate or truncate the file while the model is alive.
    pub fn load_quantized_mmap(path: &Path) -> io::Result<Self> {
        Self::load_quantized_mmap_opts(path, true)
    }

    /// [`Self::load_quantized_mmap`] with optional deferral of embedding /
    /// `lm_head` prefaulting. Callers that pass `false` should call
    /// [`Self::prefault_lm_head`] once the final table storage is chosen.
    pub fn load_quantized_mmap_opts(path: &Path, prefault_embed: bool) -> io::Result<Self> {
        let file = fs::File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < (PACKED_MAGIC.len() + 4) as u64 {
            return Err(invalid("packed checkpoint is truncated"));
        }
        // SAFETY: the file is opened read-only. Callers must not mutate the
        // checkpoint while this mapping is alive; that is the same contract as
        // the existing SafeTensors / GGUF mmap loaders.
        let mmap = unsafe { Mmap::map(&file)? };
        let mmap = Arc::new(mmap);
        let model = Self::load_quantized_from_mapped(&mmap)?;
        prefault_mapped_weights(&model);
        if prefault_embed {
            model.prefault_lm_head();
        }
        Ok(model)
    }

    /// Fault in mapped embedding and `lm_head` pages.
    pub fn prefault_lm_head(&self) {
        prefault_mapped_tables(self);
    }

    /// Parse a packed quantized checkpoint from an in-memory buffer.
    pub fn load_quantized_from_bytes(bytes: &[u8]) -> io::Result<Self> {
        Self::parse_quantized_checkpoint(bytes, None)
    }

    fn load_quantized_from_mapped(mmap: &Arc<Mmap>) -> io::Result<Self> {
        Self::parse_quantized_checkpoint(mmap, Some(mmap))
    }

    fn parse_quantized_checkpoint(bytes: &[u8], mmap: Option<&Arc<Mmap>>) -> io::Result<Self> {
        let mut r = Reader {
            data: bytes,
            pos: 0,
            payload_align: 0,
        };
        let magic = r.take(PACKED_MAGIC.len())?;
        if magic != PACKED_MAGIC {
            return Err(invalid("not a bitty packed quantized checkpoint"));
        }
        let version = r.u32()?;
        if !supported_packed_version(version) {
            return Err(invalid(format!(
                "unsupported packed checkpoint version {version} (expected {PACKED_VERSION}, {PACKED_VERSION_V2}, or {PACKED_VERSION_V3})"
            )));
        }
        r.payload_align = payload_align_for_version(version);
        let header_len = r.u32()?;
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            return Err(invalid(format!(
                "invalid checkpoint header length {header_len}"
            )));
        }
        let header_bytes = r.take(header_len as usize)?;
        let header: PackedCheckpointHeader = serde_json::from_slice(header_bytes)
            .map_err(|e| invalid(format!("invalid checkpoint header JSON: {e}")))?;
        if header.num_layers != header.config.num_layers {
            return Err(invalid(format!(
                "header layer count {} != config {}",
                header.num_layers, header.config.num_layers
            )));
        }
        let n_tensors = r.u32()?;
        if n_tensors == 0 || n_tensors > MAX_TENSORS {
            return Err(invalid(format!("invalid tensor count {n_tensors}")));
        }

        let mut map = HashMap::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = r.name()?;
            if map.contains_key(&name) {
                return Err(invalid(format!("duplicate tensor {name}")));
            }
            let kind = r.u8()?;
            let tensor = match kind {
                KIND_F32 => {
                    let (shape, data) = read_f32_tensor(&mut r)?;
                    SavedTensor::F32 { shape, data }
                }
                KIND_PACKED => SavedTensor::Packed(read_packed(&mut r, mmap)?),
                KIND_F16 => {
                    if version == PACKED_VERSION {
                        return Err(invalid(format!(
                            "f16 tensor {name} requires packed checkpoint version {PACKED_VERSION_V2} or {PACKED_VERSION_V3}"
                        )));
                    }
                    let (shape, data) = read_f16_tensor(&mut r, mmap)?;
                    SavedTensor::F16 { shape, data }
                }
                KIND_Q8 => {
                    if version == PACKED_VERSION {
                        return Err(invalid(format!(
                            "q8 tensor {name} requires packed checkpoint version {PACKED_VERSION_V2} or {PACKED_VERSION_V3}"
                        )));
                    }
                    let (shape, data, scales) = read_q8_tensor(&mut r, mmap)?;
                    SavedTensor::Q8 {
                        shape,
                        data,
                        scales,
                    }
                }
                other => return Err(invalid(format!("unknown tensor kind {other} for {name}"))),
            };
            map.insert(name, tensor);
        }
        if r.remaining() != 0 {
            return Err(invalid(format!(
                "trailing {} bytes after packed checkpoint payload",
                r.remaining()
            )));
        }

        reconstruct_model(header, map)
    }
}

/// Memory-map a packed `.bittyq` checkpoint. Alias of [`Model::load_quantized_mmap`].
pub fn load_packed_mmap(path: &Path) -> io::Result<Model> {
    Model::load_quantized_mmap(path)
}

fn prefault_bytes(bytes: &[u8]) {
    let mut i = 0;
    while i < bytes.len() {
        std::hint::black_box(bytes[i]);
        i += 4096;
    }
    if let Some(&last) = bytes.last() {
        std::hint::black_box(last);
    }
}

fn prefault_u16(values: &[u16]) {
    let mut i = 0;
    while i < values.len() {
        std::hint::black_box(values[i]);
        i += 2048;
    }
    if let Some(&last) = values.last() {
        std::hint::black_box(last);
    }
}

fn prefault_i8(values: &[i8]) {
    let mut i = 0;
    while i < values.len() {
        std::hint::black_box(values[i]);
        i += 4096;
    }
    if let Some(&last) = values.last() {
        std::hint::black_box(last);
    }
}

fn prefault_f32(values: &[f32]) {
    let mut i = 0;
    while i < values.len() {
        std::hint::black_box(values[i]);
        i += 1024;
    }
    if let Some(&last) = values.last() {
        std::hint::black_box(last);
    }
}

fn prefault_compressed(table: &CompressedMatrix) {
    if !table.payload_is_mapped() {
        return;
    }
    match table.dtype {
        EmbedDType::F16 => prefault_u16(table.f16_bits()),
        EmbedDType::Q8 => {
            prefault_i8(table.q8_data());
            prefault_f32(table.q8_scales());
        }
        EmbedDType::Q4 => {
            prefault_bytes(table.q4_data());
            prefault_u16(table.q4_scales());
        }
        EmbedDType::Fp32 => {}
    }
}

fn prefault_mapped_weights(model: &Model) {
    if let Some(layers) = model.bit_layers.as_ref() {
        for layer in layers {
            for lin in [
                &layer.attention.q_proj,
                &layer.attention.k_proj,
                &layer.attention.v_proj,
                &layer.attention.o_proj,
                &layer.ffn_up,
                &layer.ffn_gate,
                &layer.ffn_down,
            ] {
                if lin.weight_q.data.is_mapped() {
                    prefault_bytes(lin.weight_q.data.as_slice());
                }
            }
        }
    }
    if let Some(head) = model.lm_head_q.as_ref() {
        if head.weight_q.data.is_mapped() {
            prefault_bytes(head.weight_q.data.as_slice());
        }
    }
}

fn prefault_mapped_tables(model: &Model) {
    if let Some(table) = model.lm_head_c.as_ref() {
        prefault_compressed(table);
    } else if let Some(table) = model.embedding.compressed.as_ref() {
        prefault_compressed(table);
    }
}

fn reconstruct_model(
    header: PackedCheckpointHeader,
    mut map: HashMap<String, SavedTensor>,
) -> io::Result<Model> {
    let config = header.config;
    let hidden = config.hidden_size;
    let vocab = config.vocab_size;
    let kv_out = config.num_kv_heads() * config.head_dim();
    let ff = config.ff_dim();

    let embed = take_matrix(&mut map, "embed", vocab, hidden)?;
    let pos_embedding = take_opt_f32(&mut map, "pos_embed")?;
    if let Some(ref pe) = pos_embedding {
        let max_pos = config.position_embeddings.unwrap_or(config.max_seq_len);
        check_shape(pe, &[max_pos, hidden], "pos_embed")?;
    } else if config.position_embeddings.is_some() {
        return Err(invalid("missing tensor pos_embed"));
    }
    let norm = take_norm(&mut map, "norm", &config)?;
    check_shape(&norm.weight, &[hidden], "norm.weight")?;

    let mut model = Model::quantized_shell(config.clone());
    match embed {
        LoadedMatrix::F32(weight) => {
            model.embedding = Embedding::new(weight, vocab, hidden);
        }
        LoadedMatrix::Compressed(table) => {
            model.embedding = Embedding::from_compressed(table);
        }
    }
    model.pos_embedding = pos_embedding;
    model.norm = norm;

    if header.lm_head_quantized {
        let head = take_packed(&mut map, "lm_head")?;
        check_packed_shape(&head, vocab, hidden, "lm_head")?;
        model.lm_head_q = Some(head);
        if header.tied_embeddings {
            model.tie_embeddings();
        }
    } else if header.tied_embeddings {
        model.tie_embeddings();
        if let Some(bias) = take_opt_f32(&mut map, "lm_head.bias")? {
            model.lm_head.bias = Some(bias);
        }
    } else {
        match take_matrix(&mut map, "lm_head.weight", vocab, hidden)? {
            LoadedMatrix::F32(weight) => {
                let bias = take_opt_f32(&mut map, "lm_head.bias")?;
                model.lm_head = Linear::new(weight, bias);
            }
            LoadedMatrix::Compressed(table) => {
                let bias = take_opt_f32(&mut map, "lm_head.bias")?;
                model.lm_head_c = Some(table);
                model.lm_head = Linear::new(crate::embed_quant::empty_fp32_weight(), bias);
            }
        }
    }

    let mut bit_layers = Vec::with_capacity(config.num_layers);
    for i in 0..config.num_layers {
        let p = format!("layers.{i}");
        let q_proj = take_packed(&mut map, &format!("{p}.q_proj"))?;
        let k_proj = take_packed(&mut map, &format!("{p}.k_proj"))?;
        let v_proj = take_packed(&mut map, &format!("{p}.v_proj"))?;
        let o_proj = take_packed(&mut map, &format!("{p}.o_proj"))?;
        let ffn_up = take_packed(&mut map, &format!("{p}.ffn_up"))?;
        let ffn_gate = take_packed(&mut map, &format!("{p}.ffn_gate"))?;
        let ffn_down = take_packed(&mut map, &format!("{p}.ffn_down"))?;
        check_packed_shape(&q_proj, hidden, hidden, &format!("{p}.q_proj"))?;
        check_packed_shape(&k_proj, kv_out, hidden, &format!("{p}.k_proj"))?;
        check_packed_shape(&v_proj, kv_out, hidden, &format!("{p}.v_proj"))?;
        check_packed_shape(&o_proj, hidden, hidden, &format!("{p}.o_proj"))?;
        check_packed_shape(&ffn_up, ff, hidden, &format!("{p}.ffn_up"))?;
        check_packed_shape(&ffn_gate, ff, hidden, &format!("{p}.ffn_gate"))?;
        check_packed_shape(&ffn_down, hidden, ff, &format!("{p}.ffn_down"))?;

        let attn_norm = take_norm(&mut map, &format!("{p}.attn_norm"), &config)?;
        let ffn_norm = take_norm(&mut map, &format!("{p}.ffn_norm"), &config)?;
        let post_attn_norm = take_opt_norm(
            &mut map,
            &format!("{p}.post_attn_norm"),
            &config,
            config.post_attn_norm,
        )?;
        let post_ffn_norm = take_opt_norm(
            &mut map,
            &format!("{p}.post_ffn_norm"),
            &config,
            config.post_ffn_norm,
        )?;
        let ffn_sub_norm = take_opt_norm(
            &mut map,
            &format!("{p}.ffn_sub_norm"),
            &config,
            config.sub_ln,
        )?;
        let q_norm = take_opt_norm(&mut map, &format!("{p}.q_norm"), &config, config.qk_norm)?;
        let k_norm = take_opt_norm(&mut map, &format!("{p}.k_norm"), &config, config.qk_norm)?;
        let attn_sub_norm = take_opt_norm(
            &mut map,
            &format!("{p}.attn_sub_norm"),
            &config,
            config.sub_ln,
        )?;

        let mut attention = BitAttention::new(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            config.clone(),
        );
        attention.attn_sub_norm = attn_sub_norm;
        bit_layers.push(BitTransformerLayer {
            attention,
            attn_norm,
            ffn_up,
            ffn_gate,
            ffn_down,
            ffn_norm,
            post_attn_norm,
            post_ffn_norm,
            ffn_sub_norm,
            config: config.clone(),
        });
    }
    model.bit_layers = Some(bit_layers);
    model.layers.clear();

    if !map.is_empty() {
        let extra: Vec<_> = map.keys().cloned().collect();
        return Err(invalid(format!(
            "unexpected tensors in packed checkpoint: {extra:?}"
        )));
    }
    if !model.is_quantized() || !model.layers.is_empty() {
        return Err(invalid(
            "packed checkpoint reconstruction did not produce quantized layers",
        ));
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use bitllm_quantization::QuantConfig;

    fn temp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "bitty_packed_{tag}_{:?}.bittyq",
            std::thread::current().id()
        ))
    }

    #[test]
    fn rejects_bad_magic() {
        let err = match Model::load_quantized_from_bytes(b"NOTBITTY!!") {
            Ok(_) => panic!("expected bad magic to fail"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("not a bitty packed"));
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut bytes = Vec::from(PACKED_MAGIC);
        bytes.extend_from_slice(&99u32.to_le_bytes());
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(b"{}");
        let err = match Model::load_quantized_from_bytes(&bytes) {
            Ok(_) => panic!("expected unsupported version to fail"),
            Err(e) => e,
        };
        assert!(err
            .to_string()
            .contains("unsupported packed checkpoint version"));
    }

    #[test]
    fn rejects_truncated_payload() {
        let mut model = Model::new(ModelConfig::tiny_test());
        model.quantize_with_config(&QuantConfig::ternary_grouped(8));
        let path = temp_path("trunc");
        model.save_quantized(&path).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        bytes.truncate(bytes.len() / 2);
        let err = match Model::load_quantized_from_bytes(&bytes) {
            Ok(_) => panic!("expected truncated checkpoint to fail"),
            Err(e) => e,
        };
        assert!(
            err.kind() == io::ErrorKind::UnexpectedEof || err.kind() == io::ErrorKind::InvalidData,
            "truncated load should fail cleanly, got {err}"
        );
        fs::remove_file(&path).ok();
    }
}
