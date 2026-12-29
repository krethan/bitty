//! `lm_head` projection driver, INT8 activation path, and fused greedy argmax.
//!
//! The SIMD backend is resolved once per call on the calling thread and then
//! reused by every Rayon worker, so thread-local backend overrides apply to
//! the whole projection.

use crate::embed_quant::EmbedDType;
use crate::embed_quant::{
    embed_backend, f16_bits_to_f32, q4_dot_row_scalar, q4_row_bytes, q8_dot_row_scalar,
    CompressedMatrix,
};
use crate::kv_cache::{q8_n_blocks, quantize_q8_row, Q8_BLOCK};
use bitllm_quantization::SimdBackend;
use rayon::prelude::*;
use std::cell::RefCell;

/// Work (multiply-adds) below which `lm_head` stays single-threaded.
const PAR_HEAD_WORK: usize = 32_768;

/// Runtime `lm_head` storage / kernel selection (`--lm-head-quant`,
/// `BITTY_LM_HEAD_QUANT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LmHeadQuant {
    /// Q4 for large tables on quantized models, otherwise unchanged.
    #[default]
    Auto,
    /// Symmetric 4-bit weights (32-dim blocks, F16 scales) dotted against INT8 activations.
    Q4,
    /// Q8 weights dotted against INT8 activations with integer SIMD.
    Int8,
    /// F16 weights with FP32-activation SIMD dots.
    F16,
    /// Exact FP32 weights.
    Fp32,
}

impl LmHeadQuant {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "q4" | "int4" | "i4" | "q4_0" => Ok(Self::Q4),
            "int8" | "i8" | "q8" | "q8_0" => Ok(Self::Int8),
            "f16" | "fp16" | "float16" | "half" => Ok(Self::F16),
            "fp32" | "f32" => Ok(Self::Fp32),
            other => Err(format!(
                "unknown lm-head-quant '{other}' (expected auto, q4, int8, f16, or fp32)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Q4 => "q4",
            Self::Int8 => "int8",
            Self::F16 => "f16",
            Self::Fp32 => "fp32",
        }
    }

    /// Resolve a CLI override, falling back to `BITTY_LM_HEAD_QUANT`.
    pub fn resolve(cli: Option<&str>) -> Result<Self, String> {
        if let Some(v) = cli.map(str::trim).filter(|s| !s.is_empty()) {
            return Self::parse(v);
        }
        match std::env::var("BITTY_LM_HEAD_QUANT") {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Auto),
        }
    }
}

/// FP32 table size at which `auto` switches the `lm_head` to INT8.
///
/// Large vocabularies (e.g. 128k × 2560) are bandwidth-bound and tolerate Q8
/// well; smaller tables stay F16, where the SIMD F16 kernel is already cheap.
pub const AUTO_INT8_LM_HEAD_BYTES: usize = 512 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2 {
        f16c: bool,
    },
    #[cfg(target_arch = "x86_64")]
    Avx512 {
        vnni: bool,
    },
    #[cfg(target_arch = "aarch64")]
    Neon {
        dotprod: bool,
    },
}

fn select_kernel() -> Kernel {
    match embed_backend() {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 => Kernel::Avx512 {
            vnni: bitllm_quantization::simd::avx512_int8_use_vnni(),
        },
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => Kernel::Avx2 {
            f16c: is_x86_feature_detected!("f16c"),
        },
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => Kernel::Neon {
            dotprod: bitllm_quantization::simd::neon_int8_use_dotprod(),
        },
        _ => Kernel::Scalar,
    }
}

/// Block-quantized INT8 activations for `m` hidden rows.
#[derive(Default)]
struct Int8Acts {
    q: Vec<i8>,
    /// Pair-interleaved `[b_lo, b1_lo, b_hi, b1_hi]` layout for zero-shuffle AVX-512 Q4.
    q_perm: Vec<i8>,
    scales: Vec<f32>,
    corr: Vec<i32>,
    corr4: Vec<i32>,
    stride: usize,
    n_blocks: usize,
}

impl Int8Acts {
    fn fill(&mut self, hidden: &[f32], m: usize, k: usize) {
        let nb = q8_n_blocks(k);
        let stride = nb * Q8_BLOCK;
        self.stride = stride;
        self.n_blocks = nb;
        self.q.clear();
        self.q.resize(m * stride, 0);
        self.q_perm.clear();
        self.q_perm.resize(m * stride, 0);
        self.scales.resize(m * nb, 0.0);
        self.corr.resize(m * nb, 0);
        self.corr4.resize(m * nb, 0);
        for i in 0..m {
            let src = &hidden[i * k..(i + 1) * k];
            let dst = &mut self.q[i * stride..i * stride + k];
            let sc = &mut self.scales[i * nb..(i + 1) * nb];
            quantize_q8_row(src, dst, sc);
            let row = &self.q[i * stride..(i + 1) * stride];
            for (b, block) in row.as_chunks::<Q8_BLOCK>().0.iter().enumerate() {
                let sum: i32 = block.iter().map(|&v| v as i32).sum();
                self.corr[i * nb + b] = 128 * sum;
                self.corr4[i * nb + b] = 8 * sum;
            }
            let perm = &mut self.q_perm[i * stride..(i + 1) * stride];
            let mut b = 0;
            while b + 2 <= nb {
                let o = b * Q8_BLOCK;
                perm[o..o + 16].copy_from_slice(&row[o..o + 16]);
                perm[o + 16..o + 32].copy_from_slice(&row[o + 32..o + 48]);
                perm[o + 32..o + 48].copy_from_slice(&row[o + 16..o + 32]);
                perm[o + 48..o + 64].copy_from_slice(&row[o + 48..o + 64]);
                b += 2;
            }
            if b < nb {
                let o = b * Q8_BLOCK;
                perm[o..o + Q8_BLOCK].copy_from_slice(&row[o..o + Q8_BLOCK]);
            }
        }
    }
}

thread_local! {
    static ACTS: RefCell<Int8Acts> = RefCell::new(Int8Acts::default());
}

/// Scalar INT8 · Q8 dot over blocks `[from, n_blocks)`.
///
/// # Safety
/// Pointers must cover the described ranges.
#[inline]
pub(crate) unsafe fn i8_dot_tail(
    a: *const i8,
    a_scale: *const f32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    from: usize,
    n_blocks: usize,
) -> f32 {
    let mut total = 0.0f32;
    for b in from..n_blocks {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(len);
        let mut acc = 0i32;
        for i in start..end {
            acc += (*a.add(i) as i32) * (*q.add(i) as i32);
        }
        total += acc as f32 * (*scales.add(b) * *a_scale.add(b));
    }
    total
}

/// Scalar INT8 · Q4 dot over blocks `[from, n_blocks)`.
///
/// # Safety
/// Pointers must cover the described ranges.
#[inline]
pub(crate) unsafe fn i4_dot_tail(
    a: *const i8,
    a_scale: *const f32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    from: usize,
    n_blocks: usize,
) -> f32 {
    let mut total = 0.0f32;
    for b in from..n_blocks {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(len);
        let blk = q.add(b * 16);
        let mut acc = 0i32;
        for k in 0..16 {
            let byte = *blk.add(k);
            if start + k < end {
                acc += (*a.add(start + k) as i32) * (((byte & 0x0f) as i32) - 8);
            }
            if start + 16 + k < end {
                acc += (*a.add(start + 16 + k) as i32) * (((byte >> 4) as i32) - 8);
            }
        }
        let sc = f16_bits_to_f32(*scales.add(b)) * *a_scale.add(b);
        total += acc as f32 * sc;
    }
    total
}

struct Head<'a> {
    w: &'a CompressedMatrix,
    hidden: &'a [f32],
    k: usize,
    kernel: Kernel,
    acts: Option<&'a Int8Acts>,
    bias: Option<&'a [f32]>,
}

impl Head<'_> {
    #[inline]
    fn dot(&self, i: usize, j: usize) -> f32 {
        let k = self.k;
        let v = if let Some(acts) = self.acts {
            match self.w.dtype {
                EmbedDType::Q8 => self.dot_i8(acts, i, j),
                EmbedDType::Q4 => self.dot_q4_i8(acts, i, j),
                _ => unreachable!("INT8 acts only used with Q8/Q4"),
            }
        } else {
            let x = &self.hidden[i * k..(i + 1) * k];
            match self.w.dtype {
                EmbedDType::F16 => self.dot_f16(x, &self.w.f16_bits()[j * k..(j + 1) * k]),
                EmbedDType::Q8 => {
                    let nb = self.w.n_blocks();
                    self.dot_q8(
                        x,
                        &self.w.q8_data()[j * k..(j + 1) * k],
                        &self.w.q8_scales()[j * nb..(j + 1) * nb],
                    )
                }
                EmbedDType::Q4 => {
                    let nb = self.w.n_blocks();
                    let rb = q4_row_bytes(k);
                    self.dot_q4_f32(
                        x,
                        &self.w.q4_data()[j * rb..(j + 1) * rb],
                        &self.w.q4_scales()[j * nb..(j + 1) * nb],
                    )
                }
                EmbedDType::Fp32 => unreachable!("CompressedMatrix is never FP32"),
            }
        };
        match self.bias {
            Some(b) => v + b[j],
            None => v,
        }
    }

    #[inline]
    fn dot_f16(&self, x: &[f32], w: &[u16]) -> f32 {
        match self.kernel {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 { .. } => unsafe {
                crate::embed_quant::avx512::f16_dot(x.as_ptr(), w.as_ptr(), x.len())
            },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 { f16c: true } => unsafe {
                crate::embed_quant::avx2::f16_dot_f16c(x.as_ptr(), w.as_ptr(), x.len())
            },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 { f16c: false } => unsafe {
                crate::embed_quant::avx2::f16_dot_soft(x.as_ptr(), w.as_ptr(), x.len())
            },
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon { .. } => unsafe {
                crate::embed_quant::neon::f16_dot(x.as_ptr(), w.as_ptr(), x.len())
            },
            Kernel::Scalar => x
                .iter()
                .zip(w.iter())
                .map(|(&a, &h)| a * f16_bits_to_f32(h))
                .sum(),
        }
    }

    #[inline]
    fn dot_q8(&self, x: &[f32], q: &[i8], s: &[f32]) -> f32 {
        let nb = s.len();
        match self.kernel {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 { .. } => unsafe {
                crate::embed_quant::avx512::q8_dot(x.as_ptr(), q.as_ptr(), s.as_ptr(), x.len(), nb)
            },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 { .. } => unsafe {
                crate::embed_quant::avx2::q8_dot(x.as_ptr(), q.as_ptr(), s.as_ptr(), x.len(), nb)
            },
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon { .. } => unsafe {
                crate::embed_quant::neon::q8_dot(x.as_ptr(), q.as_ptr(), s.as_ptr(), x.len(), nb)
            },
            Kernel::Scalar => q8_dot_row_scalar(x, q, s, nb),
        }
    }

    #[inline]
    fn dot_q4_f32(&self, x: &[f32], q: &[u8], s: &[u16]) -> f32 {
        let nb = s.len();
        match self.kernel {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 { .. } => unsafe {
                crate::embed_quant::avx512::q4_dot_f32(
                    x.as_ptr(),
                    q.as_ptr(),
                    s.as_ptr(),
                    x.len(),
                    nb,
                )
            },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 { .. } => unsafe {
                crate::embed_quant::avx2::q4_dot_f32(
                    x.as_ptr(),
                    q.as_ptr(),
                    s.as_ptr(),
                    x.len(),
                    nb,
                )
            },
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon { .. } => unsafe {
                crate::embed_quant::neon::q4_dot_f32(
                    x.as_ptr(),
                    q.as_ptr(),
                    s.as_ptr(),
                    x.len(),
                    nb,
                )
            },
            Kernel::Scalar => q4_dot_row_scalar(x, q, s, nb),
        }
    }

    #[inline]
    fn dot_q4_i8(&self, acts: &Int8Acts, i: usize, j: usize) -> f32 {
        let k = self.k;
        let nb = acts.n_blocks;
        let rb = q4_row_bytes(k);
        let a = acts.q[i * acts.stride..(i + 1) * acts.stride].as_ptr();
        let asc = acts.scales[i * nb..(i + 1) * nb].as_ptr();
        let q = self.w.q4_data()[j * rb..(j + 1) * rb].as_ptr();
        let s = self.w.q4_scales()[j * nb..(j + 1) * nb].as_ptr();
        unsafe {
            match self.kernel {
                #[cfg(target_arch = "x86_64")]
                Kernel::Avx512 { vnni: true } => crate::embed_quant::avx512::q4_dot_vnni_fast(
                    acts.q_perm[i * acts.stride..(i + 1) * acts.stride].as_ptr(),
                    a,
                    asc,
                    acts.corr4[i * nb..(i + 1) * nb].as_ptr(),
                    q,
                    s,
                    k,
                    nb,
                ),
                #[cfg(target_arch = "x86_64")]
                Kernel::Avx512 { vnni: false } => crate::embed_quant::avx512::q4_dot_bw(
                    a,
                    asc,
                    acts.corr4[i * nb..(i + 1) * nb].as_ptr(),
                    q,
                    s,
                    k,
                    nb,
                ),
                #[cfg(target_arch = "x86_64")]
                Kernel::Avx2 { .. } => crate::embed_quant::avx2::q4_dot_i8(
                    a,
                    asc,
                    acts.corr4[i * nb..(i + 1) * nb].as_ptr(),
                    q,
                    s,
                    k,
                    nb,
                ),
                #[cfg(target_arch = "aarch64")]
                Kernel::Neon { dotprod: true } => {
                    crate::embed_quant::neon::q4_dot_sdot(a, asc, q, s, k, nb)
                }
                #[cfg(target_arch = "aarch64")]
                Kernel::Neon { dotprod: false } => {
                    crate::embed_quant::neon::q4_dot_mull(a, asc, q, s, k, nb)
                }
                Kernel::Scalar => i4_dot_tail(a, asc, q, s, k, 0, nb),
            }
        }
    }

    #[inline]
    fn dot_i8(&self, acts: &Int8Acts, i: usize, j: usize) -> f32 {
        let k = self.k;
        let nb = acts.n_blocks;
        let a = acts.q[i * acts.stride..(i + 1) * acts.stride].as_ptr();
        let asc = acts.scales[i * nb..(i + 1) * nb].as_ptr();
        let q = self.w.q8_data()[j * k..(j + 1) * k].as_ptr();
        let s = self.w.q8_scales()[j * nb..(j + 1) * nb].as_ptr();
        // SAFETY: every slice above was bounds-checked for `k` / `nb`.
        unsafe {
            match self.kernel {
                #[cfg(target_arch = "x86_64")]
                Kernel::Avx512 { vnni: true } => crate::embed_quant::avx512::i8_dot_vnni(
                    a,
                    asc,
                    acts.corr[i * nb..(i + 1) * nb].as_ptr(),
                    q,
                    s,
                    k,
                    nb,
                ),
                #[cfg(target_arch = "x86_64")]
                Kernel::Avx512 { vnni: false } => {
                    crate::embed_quant::avx512::i8_dot_bw(a, asc, q, s, k, nb)
                }
                #[cfg(target_arch = "x86_64")]
                Kernel::Avx2 { .. } => crate::embed_quant::avx2::i8_dot(a, asc, q, s, k, nb),
                #[cfg(target_arch = "aarch64")]
                Kernel::Neon { dotprod: true } => {
                    crate::embed_quant::neon::i8_dot_sdot(a, asc, q, s, k, nb)
                }
                #[cfg(target_arch = "aarch64")]
                Kernel::Neon { dotprod: false } => {
                    crate::embed_quant::neon::i8_dot_mull(a, asc, q, s, k, nb)
                }
                Kernel::Scalar => i8_dot_tail(a, asc, q, s, k, 0, nb),
            }
        }
    }

    /// Four consecutive hidden rows `i..i+4` against vocab row `j`.
    #[inline]
    fn dot4(&self, i: usize, j: usize) -> [f32; 4] {
        let k = self.k;
        #[cfg(target_arch = "x86_64")]
        {
            let fused = if let Some(acts) = self.acts {
                let nb = acts.n_blocks;
                let a = acts.q[i * acts.stride..(i + 4) * acts.stride].as_ptr();
                let asc = acts.scales[i * nb..(i + 4) * nb].as_ptr();
                match self.w.dtype {
                    EmbedDType::Q8 => {
                        let q = self.w.q8_data()[j * k..(j + 1) * k].as_ptr();
                        let s = self.w.q8_scales()[j * nb..(j + 1) * nb].as_ptr();
                        match self.kernel {
                            Kernel::Avx512 { vnni: true } => Some(unsafe {
                                crate::embed_quant::avx512::i8_dot4_vnni(
                                    a,
                                    acts.stride,
                                    asc,
                                    acts.corr[i * nb..(i + 4) * nb].as_ptr(),
                                    q,
                                    s,
                                    k,
                                    nb,
                                )
                            }),
                            Kernel::Avx2 { .. } => Some(unsafe {
                                crate::embed_quant::avx2::i8_dot4(a, acts.stride, asc, q, s, k, nb)
                            }),
                            _ => None,
                        }
                    }
                    EmbedDType::Q4 => {
                        let rb = q4_row_bytes(k);
                        let q = self.w.q4_data()[j * rb..(j + 1) * rb].as_ptr();
                        let s = self.w.q4_scales()[j * nb..(j + 1) * nb].as_ptr();
                        match self.kernel {
                            Kernel::Avx512 { vnni: true } => Some(unsafe {
                                crate::embed_quant::avx512::q4_dot4_vnni(
                                    a,
                                    acts.stride,
                                    asc,
                                    acts.corr4[i * nb..(i + 4) * nb].as_ptr(),
                                    q,
                                    s,
                                    k,
                                    nb,
                                )
                            }),
                            Kernel::Avx2 { .. } => Some(unsafe {
                                crate::embed_quant::avx2::q4_dot4_i8(
                                    a,
                                    acts.stride,
                                    asc,
                                    acts.corr4[i * nb..(i + 4) * nb].as_ptr(),
                                    q,
                                    s,
                                    k,
                                    nb,
                                )
                            }),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            } else if self.w.dtype == EmbedDType::F16 {
                let x = self.hidden[i * k..(i + 4) * k].as_ptr();
                let w = self.w.f16_bits()[j * k..(j + 1) * k].as_ptr();
                match self.kernel {
                    Kernel::Avx512 { .. } => {
                        Some(unsafe { crate::embed_quant::avx512::f16_dot4(x, w, k) })
                    }
                    Kernel::Avx2 { f16c: true } => {
                        Some(unsafe { crate::embed_quant::avx2::f16_dot4_f16c(x, w, k) })
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some(mut v) = fused {
                if let Some(b) = self.bias {
                    for o in v.iter_mut() {
                        *o += b[j];
                    }
                }
                return v;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = k;
        [
            self.dot(i, j),
            self.dot(i + 1, j),
            self.dot(i + 2, j),
            self.dot(i + 3, j),
        ]
    }
}

fn with_head<R>(
    hidden: &[f32],
    m: usize,
    k: usize,
    w: &CompressedMatrix,
    bias: Option<&[f32]>,
    f: impl FnOnce(&Head) -> R,
) -> R {
    let kernel = select_kernel();
    if w.int8_acts() && matches!(w.dtype, EmbedDType::Q8 | EmbedDType::Q4) {
        // Take the scratch out of the thread-local so a nested Rayon job on
        // this thread cannot observe a double borrow.
        let mut acts = ACTS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        acts.fill(hidden, m, k);
        let out = f(&Head {
            w,
            hidden,
            k,
            kernel,
            acts: Some(&acts),
            bias,
        });
        ACTS.with(|c| *c.borrow_mut() = acts);
        out
    } else {
        f(&Head {
            w,
            hidden,
            k,
            kernel,
            acts: None,
            bias,
        })
    }
}

/// Vocab rows per Rayon task: a few tasks per worker, at least 16 rows so
/// neighbouring tasks do not share an output cache line.
fn chunk_rows(n: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    n.div_ceil(threads * 8).max(16).next_multiple_of(16)
}

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: each task writes a disjoint set of vocab columns.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

impl OutPtr {
    #[inline]
    unsafe fn write(self, idx: usize, v: f32) {
        *self.0.add(idx) = v;
    }
}

pub(crate) fn project(
    hidden: &[f32],
    m: usize,
    k: usize,
    weight: &CompressedMatrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let n = weight.rows;
    assert_eq!(weight.cols, k);
    assert_eq!(hidden.len(), m * k);
    assert_eq!(out.len(), m * n);
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    if m == 0 || n == 0 {
        return;
    }
    let work = m.saturating_mul(n).saturating_mul(k);
    let parallel = work >= PAR_HEAD_WORK && n > 1;
    with_head(hidden, m, k, weight, bias, |head| {
        if m == 1 {
            if parallel {
                let chunk = chunk_rows(n);
                out.par_chunks_mut(chunk).enumerate().for_each(|(c, dst)| {
                    let base = c * chunk;
                    for (o, d) in dst.iter_mut().enumerate() {
                        *d = head.dot(0, base + o);
                    }
                });
            } else {
                for (j, d) in out.iter_mut().enumerate() {
                    *d = head.dot(0, j);
                }
            }
            return;
        }
        let ptr = OutPtr(out.as_mut_ptr());
        let run = |j0: usize, j1: usize| {
            for j in j0..j1 {
                let mut i = 0;
                while i + 4 <= m {
                    let v = head.dot4(i, j);
                    for (r, &val) in v.iter().enumerate() {
                        // SAFETY: column `j` belongs to this task only.
                        unsafe { ptr.write((i + r) * n + j, val) };
                    }
                    i += 4;
                }
                while i < m {
                    // SAFETY: column `j` belongs to this task only.
                    unsafe { ptr.write(i * n + j, head.dot(i, j)) };
                    i += 1;
                }
            }
        };
        if parallel {
            let chunk = chunk_rows(n);
            (0..n.div_ceil(chunk))
                .into_par_iter()
                .for_each(|c| run(c * chunk, ((c + 1) * chunk).min(n)));
        } else {
            run(0, n);
        }
    });
}

/// Running argmax. Ties keep the lowest index, matching the sampler.
#[derive(Clone, Copy, Debug)]
struct Best {
    val: f32,
    idx: u32,
}

impl Best {
    const EMPTY: Best = Best {
        val: f32::NEG_INFINITY,
        idx: u32::MAX,
    };

    #[inline]
    fn push(&mut self, val: f32, idx: u32) {
        if val > self.val || (self.idx == u32::MAX && val == self.val) {
            self.val = val;
            self.idx = idx;
        }
    }

    fn merge(self, other: Best) -> Best {
        if other.idx == u32::MAX {
            return self;
        }
        if self.idx == u32::MAX
            || other.val > self.val
            || (other.val == self.val && other.idx < self.idx)
        {
            other
        } else {
            self
        }
    }

    fn token(self) -> u32 {
        if self.idx == u32::MAX {
            0
        } else {
            self.idx
        }
    }
}

/// Fused `lm_head` projection and greedy argmax for one hidden row.
///
/// Each worker tracks its own best logit, so no `[vocab]` buffer is
/// allocated. `softcap > 0` applies Gemma-2 final logit soft-capping before
/// the comparison. The result matches argmax over [`project`]'s output.
pub fn compressed_lm_head_argmax(
    hidden: &[f32],
    weight: &CompressedMatrix,
    bias: Option<&[f32]>,
    softcap: f32,
) -> u32 {
    let k = weight.cols;
    let n = weight.rows;
    assert_eq!(hidden.len(), k);
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    if n == 0 {
        return 0;
    }
    with_head(hidden, 1, k, weight, bias, |head| {
        let scan = |j0: usize, j1: usize| {
            let mut best = Best::EMPTY;
            if softcap > 0.0 {
                for j in j0..j1 {
                    let v = softcap * (head.dot(0, j) / softcap).tanh();
                    best.push(v, j as u32);
                }
            } else {
                for j in j0..j1 {
                    best.push(head.dot(0, j), j as u32);
                }
            }
            best
        };
        let best = if n.saturating_mul(k) >= PAR_HEAD_WORK && n > 1 {
            let chunk = chunk_rows(n);
            (0..n.div_ceil(chunk))
                .into_par_iter()
                .map(|c| scan(c * chunk, ((c + 1) * chunk).min(n)))
                .reduce(|| Best::EMPTY, Best::merge)
        } else {
            scan(0, n)
        };
        best.token()
    })
}

/// Fused projection and greedy argmax for `m` hidden rows, one token each.
pub fn compressed_lm_head_argmax_batch(
    hidden: &[f32],
    m: usize,
    weight: &CompressedMatrix,
    bias: Option<&[f32]>,
    softcap: f32,
    out: &mut [u32],
) {
    let k = weight.cols;
    let n = weight.rows;
    assert_eq!(hidden.len(), m * k);
    assert_eq!(out.len(), m);
    if m == 1 {
        out[0] = compressed_lm_head_argmax(hidden, weight, bias, softcap);
        return;
    }
    if m == 0 {
        return;
    }
    if n == 0 {
        out.fill(0);
        return;
    }
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    let cap = |v: f32| {
        if softcap > 0.0 {
            softcap * (v / softcap).tanh()
        } else {
            v
        }
    };
    with_head(hidden, m, k, weight, bias, |head| {
        let chunk = chunk_rows(n);
        let scan = |j0: usize, j1: usize, best: &mut [Best]| {
            for j in j0..j1 {
                let mut i = 0;
                while i + 4 <= m {
                    let v = head.dot4(i, j);
                    for (r, &val) in v.iter().enumerate() {
                        best[i + r].push(cap(val), j as u32);
                    }
                    i += 4;
                }
                while i < m {
                    best[i].push(cap(head.dot(i, j)), j as u32);
                    i += 1;
                }
            }
        };
        let best = if m.saturating_mul(n).saturating_mul(k) >= PAR_HEAD_WORK && n > 1 {
            (0..n.div_ceil(chunk))
                .into_par_iter()
                .fold(
                    || vec![Best::EMPTY; m],
                    |mut acc, c| {
                        scan(c * chunk, ((c + 1) * chunk).min(n), &mut acc);
                        acc
                    },
                )
                .reduce(
                    || vec![Best::EMPTY; m],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x = x.merge(y);
                        }
                        a
                    },
                )
        } else {
            let mut acc = vec![Best::EMPTY; m];
            scan(0, n, &mut acc);
            acc
        };
        for (o, b) in out.iter_mut().zip(best) {
            *o = b.token();
        }
    });
}
