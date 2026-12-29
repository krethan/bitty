//! Compressed token embeddings and `lm_head` weights (F16 / Q8).
//!
//! Packed `.bittyq` checkpoints may store the `[vocab, hidden]` embedding table
//! and an untied `lm_head` as IEEE 754 binary16 or symmetric Q8 (`Q8_0`-style:
//! `i8` payloads with one `f32` scale per 32-dim block, matching the Q8
//! KV-cache). Runtime keeps those buffers compressed: lookup dequantizes only
//! the requested token row, and `lm_head` projection dots FP32 hidden states
//! against compressed rows with AVX-512, AVX2+FMA, or NEON when available.

use crate::kv_cache::{dequantize_q8_row, q8_n_blocks, quantize_q8_row, Q8_BLOCK};
use bitllm_quantization::{ByteStorage, F32Storage, I8Storage, U16Storage};
use bitllm_tensor::{DType, Tensor};
use rayon::prelude::*;
use std::cell::Cell;
use std::sync::Arc;

#[cfg(target_arch = "x86_64")]
#[path = "embed_quant_avx2.rs"]
pub(crate) mod avx2;
#[cfg(target_arch = "x86_64")]
#[path = "embed_quant_avx512.rs"]
pub(crate) mod avx512;
#[cfg(target_arch = "aarch64")]
#[path = "embed_quant_neon.rs"]
pub(crate) mod neon;

thread_local! {
    static FORCE_SCALAR: Cell<bool> = const { Cell::new(false) };
}

/// Storage dtype for token embeddings and `lm_head`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbedDType {
    /// Exact FP32 (default, `BITTYQNT1` v1).
    #[default]
    Fp32,
    /// IEEE 754 binary16.
    F16,
    /// Symmetric int8 with per-row, per-32-dim-block `f32` scales.
    Q8,
    /// Symmetric 4-bit (`[-7, +7]`) with per-row, per-32-dim-block IEEE F16 scales.
    Q4,
}

impl EmbedDType {
    /// Parse a CLI/server value (`fp32`, `f16`, or `q8`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Ok(Self::Fp32),
            "f16" | "fp16" | "float16" | "half" => Ok(Self::F16),
            "q8" | "int8" | "q8_0" => Ok(Self::Q8),
            "q4" | "int4" | "i4" | "q4_0" => Ok(Self::Q4),
            other => Err(format!(
                "unknown embed dtype '{other}' (expected fp32, f16, q8, or q4)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }
}

/// Force scalar embedding / `lm_head` kernels on this thread.
pub fn set_force_scalar(force: bool) {
    FORCE_SCALAR.with(|c| c.set(force));
}

/// True when this CPU can run the AVX2+FMA embedding kernels.
#[inline]
pub fn cpu_has_avx2_fma() -> bool {
    bitllm_quantization::simd::cpu_has_avx2_fma()
}

fn force_scalar_env() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("BITTY_FORCE_SCALAR").is_some())
}

pub(crate) fn embed_backend() -> bitllm_quantization::SimdBackend {
    if FORCE_SCALAR.with(|c| c.get()) || force_scalar_env() {
        return bitllm_quantization::SimdBackend::Scalar;
    }
    bitllm_quantization::simd_backend()
}

/// Name of the active embedding / `lm_head` SIMD backend.
#[inline]
pub fn embed_simd_backend_name() -> &'static str {
    embed_backend().as_str()
}

/// True when the AVX2 embedding / `lm_head` kernels should run.
///
/// Set `BITTY_FORCE_SCALAR=1` to keep the scalar path.
#[inline]
pub fn embed_avx2_enabled() -> bool {
    embed_backend() == bitllm_quantization::SimdBackend::Avx2
}

/// True when the AVX-512 embedding / `lm_head` kernels should run.
#[inline]
pub fn embed_avx512_enabled() -> bool {
    embed_backend() == bitllm_quantization::SimdBackend::Avx512
}

/// True when the NEON embedding / `lm_head` kernels should run.
#[inline]
pub fn embed_neon_enabled() -> bool {
    embed_backend() == bitllm_quantization::SimdBackend::Neon
}

/// Run `f` with scalar embedding kernels on this thread, then restore the flag.
pub fn with_scalar_embed<R>(f: impl FnOnce() -> R) -> R {
    let prev = FORCE_SCALAR.with(|c| c.get());
    set_force_scalar(true);
    let out = f();
    set_force_scalar(prev);
    out
}

/// Convert IEEE 754 binary16 bits to f32, including subnormals, inf, and NaN.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h as u32) & 0x3ff;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal: normalize the 10-bit mantissa into an f32 exponent.
            let mut m = mant;
            let mut e = 127 - 15 + 1;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7f80_0000)
        } else {
            f32::from_bits(sign | 0x7fc0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Convert f32 to IEEE 754 binary16 bits with round-to-nearest-even.
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mut mant = bits & 0x7f_ffff;

    if exp == 255 {
        let payload = if mant == 0 {
            0
        } else {
            0x200 | ((mant >> 13) as u16 & 0x1ff)
        };
        return sign | 0x7c00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }

    if unbiased < -14 {
        // Subnormal f16: shift the implicit 1 into the 10-bit field.
        mant |= 0x80_0000;
        let shift = (-14 - unbiased) as u32;
        let total_shift = shift + 13;
        let round_bit = 1u32 << (total_shift - 1);
        let sticky = mant & (round_bit - 1);
        let mut half_mant = mant >> total_shift;
        let round_up = (mant & round_bit) != 0 && (sticky != 0 || (half_mant & 1) != 0);
        if round_up {
            half_mant += 1;
        }
        return sign | (half_mant as u16);
    }

    let round_bit = 1u32 << 12;
    let sticky = mant & (round_bit - 1);
    let mut half_mant = mant >> 13;
    let mut half_exp = (unbiased + 15) as u16;
    let round_up = (mant & round_bit) != 0 && (sticky != 0 || (half_mant & 1) != 0);
    if round_up {
        half_mant += 1;
        if half_mant == 0x400 {
            half_mant = 0;
            half_exp += 1;
            if half_exp >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    sign | (half_exp << 10) | (half_mant as u16)
}

/// Elements per symmetric Q4 weight block (matches `Q8_BLOCK`).
pub const Q4_BLOCK: usize = Q8_BLOCK;

/// Packed byte length for one Q4 row of `cols` elements (16 bytes per 32-element block).
#[inline]
pub const fn q4_row_bytes(cols: usize) -> usize {
    cols.div_ceil(Q4_BLOCK) * (Q4_BLOCK / 2)
}

/// Quantize one FP32 row into symmetric 4-bit split-half nibbles (`u = q + 8`,
/// `q ∈ [-7, +7]`) with one IEEE F16 scale per `Q4_BLOCK` elements.
///
/// Within each 16-byte block, byte `k` (`0..16`) stores element `k` in the low
/// nibble and element `k + 16` in the high nibble. Padding lanes past `src.len()`
/// are encoded as `8` (signed 0).
pub fn quantize_q4_row(src: &[f32], dst: &mut [u8], scales: &mut [u16]) {
    let cols = src.len();
    let n_blocks = q8_n_blocks(cols);
    debug_assert_eq!(dst.len(), n_blocks * (Q4_BLOCK / 2));
    debug_assert_eq!(scales.len(), n_blocks);
    for (b, scale_slot) in scales.iter_mut().enumerate().take(n_blocks) {
        let start = b * Q4_BLOCK;
        let end = (start + Q4_BLOCK).min(cols);
        let mut absmax = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in &src[start..end] {
            let a = v.abs();
            if a > absmax {
                absmax = a;
                max_v = v;
            }
        }
        // Standard Q4_0 signed scale: maps the max-magnitude element to -8 so
        // all 16 codes [-8, +7] (nibbles 0..=15) are utilized.
        let scale_bits = f32_to_f16_bits(if absmax > 0.0 { max_v / -8.0 } else { 0.0 });
        *scale_slot = scale_bits;
        let scale = f16_bits_to_f32(scale_bits);
        let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        let out = &mut dst[b * 16..(b + 1) * 16];
        for k in 0..16 {
            let lo = if start + k < end {
                ((src[start + k] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8
            } else {
                8
            };
            let hi = if start + 16 + k < end {
                ((src[start + 16 + k] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8
            } else {
                8
            };
            out[k] = (lo & 0x0f) | ((hi & 0x0f) << 4);
        }
    }
}

/// Dequantize one Q4 row back to FP32.
pub fn dequantize_q4_row(src: &[u8], scales: &[u16], dst: &mut [f32]) {
    let cols = dst.len();
    let n_blocks = q8_n_blocks(cols);
    debug_assert_eq!(src.len(), n_blocks * (Q4_BLOCK / 2));
    debug_assert_eq!(scales.len(), n_blocks);
    for (b, &scale_bits) in scales.iter().enumerate().take(n_blocks) {
        let scale = f16_bits_to_f32(scale_bits);
        let start = b * Q4_BLOCK;
        let end = (start + Q4_BLOCK).min(cols);
        let blk = &src[b * 16..(b + 1) * 16];
        for (k, &byte) in blk.iter().enumerate() {
            if start + k < end {
                let lo = ((byte & 0x0f) as i32) - 8;
                dst[start + k] = (lo as f32) * scale;
            }
            if start + 16 + k < end {
                let hi = ((byte >> 4) as i32) - 8;
                dst[start + 16 + k] = (hi as f32) * scale;
            }
        }
    }
}

/// Scalar FP32 · Q4 row dot.
pub(crate) fn q4_dot_row_scalar(x: &[f32], q: &[u8], scales: &[u16], n_blocks: usize) -> f32 {
    let len = x.len();
    let mut total = 0.0f32;
    for (b, &scale_bits) in scales.iter().enumerate().take(n_blocks) {
        let scale = f16_bits_to_f32(scale_bits);
        let start = b * Q4_BLOCK;
        let end = (start + Q4_BLOCK).min(len);
        let blk = &q[b * 16..(b + 1) * 16];
        let mut block = 0.0f32;
        for (k, &byte) in blk.iter().enumerate() {
            if start + k < end {
                block += x[start + k] * (((byte & 0x0f) as i32 - 8) as f32);
            }
            if start + 16 + k < end {
                block += x[start + 16 + k] * (((byte >> 4) as i32 - 8) as f32);
            }
        }
        total += block * scale;
    }
    total
}

/// Compressed `[rows, cols]` matrix kept packed in memory.
#[derive(Debug)]
pub struct CompressedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub dtype: EmbedDType,
    f16: U16Storage,
    q8: I8Storage,
    q8_scales: F32Storage,
    q4: ByteStorage,
    q4_scales: U16Storage,
    /// Dot Q8 rows against block-quantized INT8 activations. Runtime-only;
    /// never serialized.
    int8_acts: std::sync::atomic::AtomicBool,
}

impl Clone for CompressedMatrix {
    fn clone(&self) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            dtype: self.dtype,
            f16: self.f16.clone(),
            q8: self.q8.clone(),
            q8_scales: self.q8_scales.clone(),
            q4: self.q4.clone(),
            q4_scales: self.q4_scales.clone(),
            int8_acts: std::sync::atomic::AtomicBool::new(self.int8_acts()),
        }
    }
}

impl CompressedMatrix {
    /// Convert a BF16 `[rows, cols]` payload directly to F16, skipping the
    /// FP32 expansion used by the generic SafeTensors loader.
    pub fn from_bf16_bytes(data: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols * 2);
        let f16 = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let bf = u16::from_le_bytes(*c);
                f32_to_f16_bits(f32::from_bits((bf as u32) << 16))
            })
            .collect();
        Self::from_f16_bits(f16, rows, cols)
    }

    /// Convert an IEEE F16 `[rows, cols]` payload, copying the bits as-is.
    pub fn from_f16_bytes(data: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols * 2);
        let f16 = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        Self::from_f16_bits(f16, rows, cols)
    }

    /// Quantize an FP32 `[rows, cols]` table into F16 or Q8.
    pub fn from_f32(data: &[f32], rows: usize, cols: usize, dtype: EmbedDType) -> Self {
        assert_eq!(data.len(), rows * cols);
        match dtype {
            EmbedDType::Fp32 => panic!("CompressedMatrix does not store FP32"),
            EmbedDType::F16 => {
                let f16 = data.iter().copied().map(f32_to_f16_bits).collect();
                Self {
                    rows,
                    cols,
                    dtype,
                    f16: U16Storage::from_vec(f16),
                    q8: I8Storage::default(),
                    q8_scales: F32Storage::default(),
                    q4: ByteStorage::default(),
                    q4_scales: U16Storage::default(),
                    int8_acts: std::sync::atomic::AtomicBool::new(false),
                }
            }
            EmbedDType::Q8 => {
                let n_blocks = q8_n_blocks(cols);
                let mut q8 = vec![0i8; rows * cols];
                let mut q8_scales = vec![0f32; rows * n_blocks];
                for r in 0..rows {
                    let src = &data[r * cols..(r + 1) * cols];
                    let dst = &mut q8[r * cols..(r + 1) * cols];
                    let scales = &mut q8_scales[r * n_blocks..(r + 1) * n_blocks];
                    quantize_q8_row(src, dst, scales);
                }
                Self {
                    rows,
                    cols,
                    dtype,
                    f16: U16Storage::default(),
                    q8: I8Storage::from_vec(q8),
                    q8_scales: F32Storage::from_vec(q8_scales),
                    q4: ByteStorage::default(),
                    q4_scales: U16Storage::default(),
                    int8_acts: std::sync::atomic::AtomicBool::new(false),
                }
            }
            EmbedDType::Q4 => {
                let n_blocks = q8_n_blocks(cols);
                let rb = q4_row_bytes(cols);
                let mut q4 = vec![0u8; rows * rb];
                let mut q4_scales = vec![0u16; rows * n_blocks];
                for r in 0..rows {
                    let src = &data[r * cols..(r + 1) * cols];
                    let dst = &mut q4[r * rb..(r + 1) * rb];
                    let scales = &mut q4_scales[r * n_blocks..(r + 1) * n_blocks];
                    quantize_q4_row(src, dst, scales);
                }
                Self::from_q4(q4, q4_scales, rows, cols)
            }
        }
    }

    /// Reconstruct a compressed matrix from checkpoint payloads.
    pub fn from_f16_bits(bits: Vec<u16>, rows: usize, cols: usize) -> Self {
        Self::from_f16_storage(U16Storage::from_vec(bits), rows, cols)
    }

    /// Reconstruct a compressed matrix from owned or mapped F16 bits.
    pub fn from_f16_storage(bits: U16Storage, rows: usize, cols: usize) -> Self {
        assert_eq!(bits.len(), rows * cols);
        Self {
            rows,
            cols,
            dtype: EmbedDType::F16,
            f16: bits,
            q8: I8Storage::default(),
            q8_scales: F32Storage::default(),
            q4: ByteStorage::default(),
            q4_scales: U16Storage::default(),
            int8_acts: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Reconstruct a Q8 matrix from `i8` payloads and per-block scales.
    pub fn from_q8(data: Vec<i8>, scales: Vec<f32>, rows: usize, cols: usize) -> Self {
        Self::from_q8_storage(
            I8Storage::from_vec(data),
            F32Storage::from_vec(scales),
            rows,
            cols,
        )
    }

    /// Reconstruct a Q8 matrix from owned or mapped payloads.
    pub fn from_q8_storage(data: I8Storage, scales: F32Storage, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);
        assert_eq!(scales.len(), rows * q8_n_blocks(cols));
        Self {
            rows,
            cols,
            dtype: EmbedDType::Q8,
            f16: U16Storage::default(),
            q8: data,
            q8_scales: scales,
            q4: ByteStorage::default(),
            q4_scales: U16Storage::default(),
            int8_acts: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Reconstruct a Q4 matrix from packed nibble payloads and per-block F16 scales.
    pub fn from_q4(data: Vec<u8>, scales: Vec<u16>, rows: usize, cols: usize) -> Self {
        Self::from_q4_storage(
            ByteStorage::from_vec(data),
            U16Storage::from_vec(scales),
            rows,
            cols,
        )
    }

    /// Reconstruct a Q4 matrix from owned or mapped payloads.
    pub fn from_q4_storage(
        data: ByteStorage,
        scales: U16Storage,
        rows: usize,
        cols: usize,
    ) -> Self {
        assert_eq!(data.len(), rows * q4_row_bytes(cols));
        assert_eq!(scales.len(), rows * q8_n_blocks(cols));
        Self {
            rows,
            cols,
            dtype: EmbedDType::Q4,
            f16: U16Storage::default(),
            q8: I8Storage::default(),
            q8_scales: F32Storage::default(),
            q4: data,
            q4_scales: scales,
            int8_acts: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// True when the compressed payload is a zero-copy mmap view.
    pub fn payload_is_mapped(&self) -> bool {
        match self.dtype {
            EmbedDType::Fp32 => false,
            EmbedDType::F16 => self.f16.is_mapped(),
            EmbedDType::Q8 => self.q8.is_mapped(),
            EmbedDType::Q4 => self.q4.is_mapped(),
        }
    }

    pub fn nbytes(&self) -> usize {
        match self.dtype {
            EmbedDType::Fp32 => self.rows * self.cols * 4,
            EmbedDType::F16 => self.f16.len() * 2,
            EmbedDType::Q8 => self.q8.len() + self.q8_scales.len() * 4,
            EmbedDType::Q4 => self.q4.len() + self.q4_scales.len() * 2,
        }
    }

    pub fn f16_bits(&self) -> &[u16] {
        self.f16.as_slice()
    }

    pub fn q8_data(&self) -> &[i8] {
        self.q8.as_slice()
    }

    pub fn q8_scales(&self) -> &[f32] {
        self.q8_scales.as_slice()
    }

    pub fn q4_data(&self) -> &[u8] {
        self.q4.as_slice()
    }

    pub fn q4_scales(&self) -> &[u16] {
        self.q4_scales.as_slice()
    }

    pub fn n_blocks(&self) -> usize {
        q8_n_blocks(self.cols)
    }

    /// Dequantize one row into `dst` (`dst.len() == cols`).
    pub fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.cols);
        debug_assert!(row < self.rows);
        match self.dtype {
            EmbedDType::Fp32 => unreachable!("CompressedMatrix is never FP32"),
            EmbedDType::F16 => {
                let src = &self.f16[row * self.cols..(row + 1) * self.cols];
                for (d, &h) in dst.iter_mut().zip(src.iter()) {
                    *d = f16_bits_to_f32(h);
                }
            }
            EmbedDType::Q8 => {
                let n_blocks = self.n_blocks();
                let src = &self.q8[row * self.cols..(row + 1) * self.cols];
                let scales = &self.q8_scales[row * n_blocks..(row + 1) * n_blocks];
                dequantize_q8_row(src, scales, dst);
            }
            EmbedDType::Q4 => {
                let n_blocks = self.n_blocks();
                let rb = q4_row_bytes(self.cols);
                let src = &self.q4[row * rb..(row + 1) * rb];
                let scales = &self.q4_scales[row * n_blocks..(row + 1) * n_blocks];
                dequantize_q4_row(src, scales, dst);
            }
        }
    }

    /// True when Q8 rows are dotted against INT8 activations.
    pub fn int8_acts(&self) -> bool {
        self.int8_acts.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Enable or disable the INT8-activation dot path for Q8 / Q4 tables.
    pub fn set_int8_acts(&self, enabled: bool) {
        self.int8_acts.store(
            enabled && matches!(self.dtype, EmbedDType::Q8 | EmbedDType::Q4),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// Builder form of [`Self::set_int8_acts`].
    pub fn with_int8_acts(self, enabled: bool) -> Self {
        self.set_int8_acts(enabled);
        self
    }

    /// Transcode into another compressed dtype one row chunk at a time,
    /// releasing resident mmap pages of the source as they are consumed.
    pub fn transcode(&self, dtype: EmbedDType) -> Self {
        let (rows, cols) = (self.rows, self.cols);
        let fill = |r: usize, buf: &mut [f32]| self.dequant_row(r, buf);
        let release = |r0: usize, r1: usize| {
            self.f16.release_mapped_pages(r0 * cols, r1 * cols);
            self.q8.release_mapped_pages(r0 * cols, r1 * cols);
            let nb = self.n_blocks();
            self.q8_scales.release_mapped_pages(r0 * nb, r1 * nb);
            self.q4_scales.release_mapped_pages(r0 * nb, r1 * nb);
        };
        Self::build(rows, cols, dtype, fill, release)
    }

    /// Parallel variant of [`Self::from_f32`] for large tables.
    pub fn from_f32_parallel(data: &[f32], rows: usize, cols: usize, dtype: EmbedDType) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self::build(
            rows,
            cols,
            dtype,
            |r, buf| buf.copy_from_slice(&data[r * cols..(r + 1) * cols]),
            |_, _| {},
        )
    }

    fn build(
        rows: usize,
        cols: usize,
        dtype: EmbedDType,
        fill: impl Fn(usize, &mut [f32]) + Sync,
        release: impl Fn(usize, usize),
    ) -> Self {
        const CHUNK: usize = 4096;
        match dtype {
            EmbedDType::Fp32 => panic!("CompressedMatrix does not store FP32"),
            EmbedDType::F16 => {
                let mut f16 = vec![0u16; rows * cols];
                for (ci, dst) in f16.chunks_mut(CHUNK * cols.max(1)).enumerate() {
                    let r0 = ci * CHUNK;
                    dst.par_chunks_mut(cols.max(1)).enumerate().for_each_init(
                        || vec![0f32; cols],
                        |buf, (i, d)| {
                            fill(r0 + i, buf);
                            for (o, &v) in d.iter_mut().zip(buf.iter()) {
                                *o = f32_to_f16_bits(v);
                            }
                        },
                    );
                    release(r0, (r0 + CHUNK).min(rows));
                }
                Self::from_f16_bits(f16, rows, cols)
            }
            EmbedDType::Q8 => {
                let nb = q8_n_blocks(cols);
                let mut q8 = vec![0i8; rows * cols];
                let mut scales = vec![0f32; rows * nb];
                let mut r0 = 0;
                while r0 < rows {
                    let r1 = (r0 + CHUNK).min(rows);
                    q8[r0 * cols..r1 * cols]
                        .par_chunks_mut(cols.max(1))
                        .zip(scales[r0 * nb..r1 * nb].par_chunks_mut(nb.max(1)))
                        .enumerate()
                        .for_each_init(
                            || vec![0f32; cols],
                            |buf, (i, (d, s))| {
                                fill(r0 + i, buf);
                                quantize_q8_row(buf, d, s);
                            },
                        );
                    release(r0, r1);
                    r0 = r1;
                }
                Self::from_q8(q8, scales, rows, cols)
            }
            EmbedDType::Q4 => {
                let nb = q8_n_blocks(cols);
                let rb = q4_row_bytes(cols);
                let mut q4 = vec![0u8; rows * rb];
                let mut scales = vec![0u16; rows * nb];
                let mut r0 = 0;
                while r0 < rows {
                    let r1 = (r0 + CHUNK).min(rows);
                    q4[r0 * rb..r1 * rb]
                        .par_chunks_mut(rb.max(1))
                        .zip(scales[r0 * nb..r1 * nb].par_chunks_mut(nb.max(1)))
                        .enumerate()
                        .for_each_init(
                            || vec![0f32; cols],
                            |buf, (i, (d, s))| {
                                fill(r0 + i, buf);
                                quantize_q4_row(buf, d, s);
                            },
                        );
                    release(r0, r1);
                    r0 = r1;
                }
                Self::from_q4(q4, scales, rows, cols)
            }
        }
    }

    /// Expand the full table to FP32. Used by tests and diagnostics, not the
    /// hot inference path.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequant_row(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }
}

/// Placeholder FP32 tensor used when the real table lives in compressed form.
pub fn empty_fp32_weight() -> Tensor {
    Tensor::from_slice(&[], &[0, 0])
}

/// Shared compressed embedding / `lm_head` table.
pub type SharedCompressed = Arc<CompressedMatrix>;

/// Scalar FP32 · Q8 row dot.
pub(crate) fn q8_dot_row_scalar(x: &[f32], q: &[i8], scales: &[f32], n_blocks: usize) -> f32 {
    let len = x.len();
    let mut total = 0.0f32;
    for (b, &scale) in scales.iter().enumerate().take(n_blocks) {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(len);
        let mut block = 0.0f32;
        for i in start..end {
            block += x[i] * (q[i] as f32);
        }
        total += block * scale;
    }
    total
}

/// `lm_head` projection: `out[m, vocab] = hidden[m, hidden] · W[vocab, hidden]^T`.
///
/// `weight` stays compressed. Vocab rows are split into contiguous chunks
/// across the Rayon pool when the multiply-add count is large, and logits are
/// written straight into `out`.
pub fn compressed_lm_head(
    hidden: &[f32],
    m: usize,
    k: usize,
    weight: &CompressedMatrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    crate::lm_head::project(hidden, m, k, weight, bias, out);
}

/// Convenience wrapper that allocates the `[m, vocab]` logit tensor.
pub fn compressed_lm_head_tensor(
    hidden: &Tensor,
    weight: &CompressedMatrix,
    bias: Option<&Tensor>,
) -> Tensor {
    let m = hidden.shape()[0];
    let k = hidden.shape()[1];
    let n = weight.rows;
    let mut result = Tensor::zeros(&[m, n], DType::F32);
    let bias_slice = bias.map(|b| b.as_f32_slice());
    compressed_lm_head(
        hidden.as_f32_slice(),
        m,
        k,
        weight,
        bias_slice,
        result.as_f32_slice_mut(),
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_normals_and_subnormals() {
        let values = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            65504.0,
            -65504.0,
            6.1035156e-5, // smallest positive normal
            5.9604645e-8, // smallest positive subnormal
            1.0e-6,
            -0.333,
        ];
        for &v in &values {
            let bits = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(bits);
            let tol = v.abs() * 1e-3 + 1e-7;
            assert!(
                (back - v).abs() <= tol,
                "f16 roundtrip {v} -> {bits:#06x} -> {back}"
            );
        }
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NEG_INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn q8_row_matches_kv_block_layout() {
        let cols = 37;
        let row: Vec<f32> = (0..cols).map(|i| (i as f32 - 18.0) * 0.07).collect();
        let mat = CompressedMatrix::from_f32(&row, 1, cols, EmbedDType::Q8);
        let mut deq = vec![0f32; cols];
        mat.dequant_row(0, &mut deq);
        for i in 0..cols {
            assert!((deq[i] - row[i]).abs() < 0.02, "q8 dequant mismatch at {i}");
        }
        assert_eq!(mat.n_blocks(), q8_n_blocks(cols));
        assert_eq!(mat.q8_scales().len(), q8_n_blocks(cols));
    }

    fn reference_logits(hidden: &[f32], m: usize, k: usize, w: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for t in 0..k {
                    acc += hidden[i * k + t] * w[j * k + t];
                }
                out[i * n + j] = acc;
            }
        }
        out
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn simd_matches_scalar_f16_and_q8_odd_dims() {
        let m_vals = [1usize, 3];
        let n = 17usize;
        let k = 37usize;
        let hidden: Vec<f32> = (0..3 * k)
            .map(|i| ((i * 13) % 29) as f32 / 29.0 - 0.5)
            .collect();
        let weight: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7) % 31) as f32 / 31.0 - 0.4)
            .collect();

        for backend in bitllm_quantization::available_simd_backends() {
            bitllm_quantization::simd::with_simd_backend(backend, || {
                for dtype in [EmbedDType::F16, EmbedDType::Q8] {
                    let mat = CompressedMatrix::from_f32(&weight, n, k, dtype);
                    let deq = mat.to_f32_vec();
                    for &m in &m_vals {
                        let h = &hidden[..m * k];
                        let mut simd = vec![0f32; m * n];
                        compressed_lm_head(h, m, k, &mat, None, &mut simd);
                        let mut scalar = vec![0f32; m * n];
                        with_scalar_embed(|| compressed_lm_head(h, m, k, &mat, None, &mut scalar));
                        let diff = max_abs(&simd, &scalar);
                        assert!(
                            diff <= 1e-4,
                            "{dtype:?} {} vs scalar m={m} max abs {diff}",
                            embed_simd_backend_name()
                        );
                        let refer = reference_logits(h, m, k, &deq, n);
                        let acc = max_abs(&scalar, &refer);
                        assert!(
                            acc <= 1e-4,
                            "{dtype:?} scalar vs dequant reference m={m} max abs {acc}"
                        );
                    }
                }
            });
        }
    }
}
