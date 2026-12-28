//! Cache-friendly prepacked 2-weight LUT ternary representation and GEMV/GEMM driver.
//!
//! Each pair of consecutive ternary weights `(w0, w1) in {-1, 0, +1}^2` has 9
//! states (`0..9`), fitting in a 4-bit nibble (`0..15`). Two pairs pack into
//! one byte — **2.0 bits/weight**, identical in size to the canonical 2-bit
//! packed format, with zero memory expansion.
//!
//! Layout is chosen at load time for the host CPU's fastest SIMD backend:
//! - `LutLayout::Vbmi64x16`: AVX-512 VBMI + VNNI (`vpermb` + `vpdpbusd`),
//!   `[N/64, K/16, 4, 64]` — 9 instructions per 256 weights, zero `i16` overflow,
//!   zero stack accumulator traffic.
//! - `LutLayout::TileNx4 { nr }`: AVX-512BW (`nr = 64`), AVX2 (`nr = 32`),
//!   ARM NEON (`nr = 16`), or scalar (`nr = 16`), `[N/nr, K/4, nr]` —
//!   sequential cache-line streaming with `vpshufb` / `vqtbl1q_s8`.
//!
//! Environment:
//! - `BITTY_TERNARY_KERNEL=auto|lut|int8` (default `auto`, which uses LUT
//!   kernels whenever weights are prepacked).

use crate::scheme::{QuantScheme, QuantizedTensor};
use crate::simd::{self, ternary_scale_mode, write_ternary_i8_scales, ScaleMode};
use crate::storage::ByteStorage;
use rayon::prelude::*;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

/// Runtime ternary kernel selector (`BITTY_TERNARY_KERNEL=auto|lut|int8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TernaryKernelMode {
    /// Use prepacked LUT kernels when available (default).
    Auto,
    /// Force prepacked LUT kernels.
    Lut,
    /// Force the legacy chunk-major INT8/FP32 kernels (for A/B benchmarking).
    Int8,
}

const TK_UNSET: u8 = 255;
const TK_AUTO: u8 = 0;
const TK_LUT: u8 = 1;
const TK_INT8: u8 = 2;

static TK_OVERRIDE: AtomicU8 = AtomicU8::new(TK_UNSET);

thread_local! {
    static TK_TLS: Cell<Option<TernaryKernelMode>> = const { Cell::new(None) };
    static SCRATCH_VBMI: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static SCRATCH_SIGNED: RefCell<Vec<i8>> = const { RefCell::new(Vec::new()) };
}

impl TernaryKernelMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Lut => "lut",
            Self::Int8 => "int8",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "lut" | "tl1" => Ok(Self::Lut),
            "int8" | "vnni" | "legacy" => Ok(Self::Int8),
            other => Err(format!(
                "unknown ternary kernel '{other}' (expected auto, lut, or int8)"
            )),
        }
    }

    fn to_code(self) -> u8 {
        match self {
            Self::Auto => TK_AUTO,
            Self::Lut => TK_LUT,
            Self::Int8 => TK_INT8,
        }
    }

    fn from_code(code: u8) -> Self {
        match code {
            TK_LUT => Self::Lut,
            TK_INT8 => Self::Int8,
            _ => Self::Auto,
        }
    }
}

fn env_ternary_kernel_mode() -> TernaryKernelMode {
    static MODE: OnceLock<TernaryKernelMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("BITTY_TERNARY_KERNEL") {
        Ok(v) => TernaryKernelMode::parse(&v).unwrap_or(TernaryKernelMode::Auto),
        Err(_) => TernaryKernelMode::Auto,
    })
}

/// Active ternary kernel mode (TLS override → process override → `BITTY_TERNARY_KERNEL` → `Auto`).
#[inline]
pub fn ternary_kernel_mode() -> TernaryKernelMode {
    if let Some(m) = TK_TLS.with(|c| c.get()) {
        return m;
    }
    let code = TK_OVERRIDE.load(Ordering::Relaxed);
    if code != TK_UNSET {
        return TernaryKernelMode::from_code(code);
    }
    env_ternary_kernel_mode()
}

/// Set a process-wide ternary kernel override (`None` restores env default).
pub fn set_ternary_kernel_mode(mode: Option<TernaryKernelMode>) {
    TK_OVERRIDE.store(mode.map_or(TK_UNSET, |m| m.to_code()), Ordering::Relaxed);
}

/// Run `f` with `mode` active on this thread, restoring the previous override.
pub fn with_ternary_kernel_mode<R>(mode: TernaryKernelMode, f: impl FnOnce() -> R) -> R {
    let prev = TK_TLS.with(|c| c.get());
    TK_TLS.with(|c| c.set(Some(mode)));
    let out = f();
    TK_TLS.with(|c| c.set(prev));
    out
}

/// True when LUT ternary kernels should be used (i.e. mode is `Auto` or `Lut`).
#[inline]
pub fn lut_kernel_enabled() -> bool {
    !matches!(ternary_kernel_mode(), TernaryKernelMode::Int8)
}

/// Prepacked LUT tile layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LutLayout {
    /// AVX-512 VBMI + VNNI (`vpermb` + `vpdpbusd`): `[N/64, K/16, 4, 64]`.
    /// Each 64B block covers 16 output rows x 16 k-elements (4 bytes/row).
    /// Byte `4*r + c` (`c in 0..4`):
    ///   low nibble  = 2-weight state for `(k0 + 2*c, k0 + 2*c + 1)`
    ///   high nibble = 2-weight state for `(k0 + 8 + 2*c, k0 + 8 + 2*c + 1)`
    Vbmi64x16,
    /// AVX-512BW (`nr = 64`), AVX2 (`nr = 32`), NEON (`nr = 16`), or scalar (`nr = 16`):
    /// `[N/nr, K/4, nr]`. Byte `r` covers 1 output row x 4 k-elements:
    ///   low nibble  = 2-weight state for `(4q, 4q + 1)`
    ///   high nibble = 2-weight state for `(4q + 2, 4q + 3)`
    TileNx4 { nr: usize },
}

impl LutLayout {
    /// Output rows per tile.
    #[inline]
    pub const fn nr(self) -> usize {
        match self {
            Self::Vbmi64x16 => 64,
            Self::TileNx4 { nr } => nr,
        }
    }

    /// Reduction-dimension step per prepacked block.
    #[inline]
    pub const fn k_step(self) -> usize {
        match self {
            Self::Vbmi64x16 => 16,
            Self::TileNx4 { .. } => 4,
        }
    }
}

/// Choose the fastest LUT layout for the active SIMD backend and `group_size`.
pub fn preferred_lut_layout(group_size: usize) -> LutLayout {
    match simd::simd_backend() {
        simd::SimdBackend::Avx512 => {
            if simd::avx512_lut_use_vbmi_vnni()
                && (group_size == 0 || group_size.is_multiple_of(16))
            {
                LutLayout::Vbmi64x16
            } else {
                LutLayout::TileNx4 { nr: 64 }
            }
        }
        simd::SimdBackend::Avx2 => LutLayout::TileNx4 { nr: 32 },
        simd::SimdBackend::Neon | simd::SimdBackend::Scalar => LutLayout::TileNx4 { nr: 16 },
    }
}

/// Cache-friendly prepacked 2-weight LUT ternary weight buffer.
#[derive(Debug, Clone)]
pub struct LutPrepacked {
    pub layout: LutLayout,
    pub data: Vec<u8>,
    pub n: usize,
    pub k: usize,
    pub n_padded: usize,
    pub k_padded: usize,
}

/// Map a 2-bit canonical ternary field (`01`=+1, `00`=-1, `10`/`11`=0) to `t in {0, 1, 2}`.
#[inline(always)]
fn field_to_t(v: u8) -> u8 {
    match v {
        0b00 => 0, // -1
        0b01 => 2, // +1
        _ => 1,    // 0
    }
}

/// Map `t in {0, 1, 2}` back to canonical 2-bit field (`00`=-1, `10`=0, `01`=+1).
#[inline(always)]
fn t_to_field(t: u8) -> u8 {
    match t {
        0 => 0b00,
        2 => 0b01,
        _ => 0b10,
    }
}

/// Read ternary `t in {0, 1, 2}` at `(j, pos)` from canonical `[k/4, n]` raw bytes.
/// Out-of-bounds `(j >= n || pos >= k)` returns `1` (weight `0`).
#[inline(always)]
fn read_canonical_t(raw: &[u8], n: usize, k: usize, j: usize, pos: usize) -> u8 {
    if j >= n || pos >= k {
        return 1;
    }
    let byte = unsafe { *raw.get_unchecked((pos >> 2) * n + j) };
    field_to_t((byte >> ((pos & 3) * 2)) & 0b11)
}

/// Encode pair `(t0, t1)` into 4-bit state `0..9` (`4` = `(0, 0)`).
#[inline(always)]
fn encode_pair(t0: u8, t1: u8) -> u8 {
    t0 + 3 * t1
}

/// Fast byte-to-byte lookup converting a canonical 4-weight byte (packed as
/// `(w0, w1, w2, w3)` in 2-bit fields) directly into a 2-nibble LUT state byte
/// (`lo = state(w0, w1)`, `hi = state(w2, w3)`).
const CANONICAL_TO_LUT_BYTE: [u8; 256] = {
    let mut tbl = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let f0 = (b & 0b11) as u8;
        let f1 = ((b >> 2) & 0b11) as u8;
        let f2 = ((b >> 4) & 0b11) as u8;
        let f3 = ((b >> 6) & 0b11) as u8;
        let t0 = match f0 {
            0 => 0,
            1 => 2,
            _ => 1,
        };
        let t1 = match f1 {
            0 => 0,
            1 => 2,
            _ => 1,
        };
        let t2 = match f2 {
            0 => 0,
            1 => 2,
            _ => 1,
        };
        let t3 = match f3 {
            0 => 0,
            1 => 2,
            _ => 1,
        };
        let lo = t0 + 3 * t1;
        let hi = t2 + 3 * t3;
        tbl[b] = lo | (hi << 4);
        b += 1;
    }
    tbl
};

impl LutPrepacked {
    /// Prepack canonical chunk-major `[k/4, n]` ternary bytes using the host's
    /// preferred layout.
    pub fn pack_from_canonical(raw: &[u8], n: usize, k: usize, group_size: usize) -> Self {
        let layout = preferred_lut_layout(group_size);
        Self::pack_with_layout(raw, n, k, layout)
    }

    /// Prepack canonical chunk-major `[k/4, n]` ternary bytes into `layout`.
    pub fn pack_with_layout(raw: &[u8], n: usize, k: usize, layout: LutLayout) -> Self {
        let nr = layout.nr();
        let k_step = layout.k_step();
        let n_padded = n.next_multiple_of(nr).max(nr);
        let k_padded = k.next_multiple_of(k_step).max(k_step);
        let n_tiles = n_padded / nr;
        let total_bytes = (n_padded * k_padded) / 4;
        let mut data = vec![0x44u8; total_bytes]; // 0x44 = (0,0) in both nibbles

        let aligned_fast = n.is_multiple_of(nr) && k.is_multiple_of(k_step);
        let tile_bytes = total_bytes / n_tiles;

        let pack_tile = |nt: usize, dst_tile: &mut [u8]| {
            let j_base = nt * nr;
            match layout {
                LutLayout::Vbmi64x16 => {
                    let k_groups = k_padded / 16;
                    if aligned_fast {
                        // Fast path: every k-group is 4 consecutive canonical quads!
                        // Quad 4*kg + 0 has (k0..k3), +1 has (k4..k7), +2 has (k8..k11), +3 has (k12..k15).
                        for kg in 0..k_groups {
                            let q_base = kg * 4;
                            let r0 = &raw[q_base * n + j_base..q_base * n + j_base + 64];
                            let r1 =
                                &raw[(q_base + 1) * n + j_base..(q_base + 1) * n + j_base + 64];
                            let r2 =
                                &raw[(q_base + 2) * n + j_base..(q_base + 2) * n + j_base + 64];
                            let r3 =
                                &raw[(q_base + 3) * n + j_base..(q_base + 3) * n + j_base + 64];
                            let dst = &mut dst_tile[kg * 256..(kg + 1) * 256];
                            for st in 0..4usize {
                                for r in 0..16usize {
                                    let idx = st * 16 + r;
                                    let c0 = CANONICAL_TO_LUT_BYTE[r0[idx] as usize]; // lo=(0,1), hi=(2,3)
                                    let c1 = CANONICAL_TO_LUT_BYTE[r1[idx] as usize]; // lo=(4,5), hi=(6,7)
                                    let c2 = CANONICAL_TO_LUT_BYTE[r2[idx] as usize]; // lo=(8,9), hi=(10,11)
                                    let c3 = CANONICAL_TO_LUT_BYTE[r3[idx] as usize]; // lo=(12,13), hi=(14,15)
                                    let base = st * 64 + r * 4;
                                    dst[base] = (c0 & 0x0F) | ((c2 & 0x0F) << 4);
                                    dst[base + 1] = (c0 >> 4) | (c2 & 0xF0);
                                    dst[base + 2] = (c1 & 0x0F) | ((c3 & 0x0F) << 4);
                                    dst[base + 3] = (c1 >> 4) | (c3 & 0xF0);
                                }
                            }
                        }
                    } else {
                        for kg in 0..k_groups {
                            let k0 = kg * 16;
                            let dst = &mut dst_tile[kg * 256..(kg + 1) * 256];
                            for st in 0..4usize {
                                for r in 0..16usize {
                                    let j = j_base + st * 16 + r;
                                    if j >= n {
                                        continue;
                                    }
                                    let base = st * 64 + r * 4;
                                    for c in 0..4usize {
                                        let lo = encode_pair(
                                            read_canonical_t(raw, n, k, j, k0 + 2 * c),
                                            read_canonical_t(raw, n, k, j, k0 + 2 * c + 1),
                                        );
                                        let hi = encode_pair(
                                            read_canonical_t(raw, n, k, j, k0 + 8 + 2 * c),
                                            read_canonical_t(raw, n, k, j, k0 + 8 + 2 * c + 1),
                                        );
                                        dst[base + c] = lo | (hi << 4);
                                    }
                                }
                            }
                        }
                    }
                }
                LutLayout::TileNx4 { nr } => {
                    let k_quads = k_padded / 4;
                    if aligned_fast {
                        for q in 0..k_quads {
                            let src = &raw[q * n + j_base..q * n + j_base + nr];
                            let dst = &mut dst_tile[q * nr..(q + 1) * nr];
                            for (d, &s_byte) in dst.iter_mut().zip(src.iter()) {
                                *d = CANONICAL_TO_LUT_BYTE[s_byte as usize];
                            }
                        }
                    } else {
                        for q in 0..k_quads {
                            let k0 = q * 4;
                            let dst = &mut dst_tile[q * nr..(q + 1) * nr];
                            for (r, d) in dst.iter_mut().enumerate() {
                                let j = j_base + r;
                                if j >= n {
                                    continue;
                                }
                                let lo = encode_pair(
                                    read_canonical_t(raw, n, k, j, k0),
                                    read_canonical_t(raw, n, k, j, k0 + 1),
                                );
                                let hi = encode_pair(
                                    read_canonical_t(raw, n, k, j, k0 + 2),
                                    read_canonical_t(raw, n, k, j, k0 + 3),
                                );
                                *d = lo | (hi << 4);
                            }
                        }
                    }
                }
            }
        };

        if n_tiles > 1 && n * k >= 65_536 && rayon::current_num_threads() > 1 {
            data.par_chunks_mut(tile_bytes)
                .enumerate()
                .for_each(|(nt, dst_tile)| pack_tile(nt, dst_tile));
        } else {
            for (nt, dst_tile) in data.chunks_mut(tile_bytes).enumerate() {
                pack_tile(nt, dst_tile);
            }
        }

        Self {
            layout,
            data,
            n,
            k,
            n_padded,
            k_padded,
        }
    }

    /// Reconstruct canonical chunk-major `[k.div_ceil(4), n]` ternary bytes losslessly.
    pub fn unpack_to_canonical(&self) -> Vec<u8> {
        let k_quads_out = self.k.div_ceil(4);
        let mut raw = vec![0xAAu8; k_quads_out * self.n]; // 0xAA = all zeros (10_10_10_10)
        for j in 0..self.n {
            for q in 0..k_quads_out {
                let mut byte = 0u8;
                for pos in 0..4usize {
                    let t_idx = q * 4 + pos;
                    let f = if t_idx < self.k {
                        let w = self.get_weight(j, t_idx);
                        t_to_field((w + 1) as u8)
                    } else {
                        0b10
                    };
                    byte |= f << (2 * pos);
                }
                raw[q * self.n + j] = byte;
            }
        }
        raw
    }

    /// Read a single ternary weight `in {-1, 0, +1}` at output row `j` and column `t`.
    #[inline]
    pub fn get_weight(&self, j: usize, t: usize) -> i32 {
        debug_assert!(j < self.n && t < self.k);
        let state = match self.layout {
            LutLayout::Vbmi64x16 => {
                let nt = j / 64;
                let rem = j % 64;
                let st = rem / 16;
                let r = rem % 16;
                let kg = t / 16;
                let k_rem = t % 16;
                let k_groups = self.k_padded / 16;
                let is_hi = k_rem >= 8;
                let c = (k_rem & 7) / 2;
                let byte = self.data[((nt * k_groups + kg) * 4 + st) * 64 + r * 4 + c];
                if is_hi {
                    byte >> 4
                } else {
                    byte & 0x0F
                }
            }
            LutLayout::TileNx4 { nr } => {
                let nt = j / nr;
                let r = j % nr;
                let q = t / 4;
                let k_quads = self.k_padded / 4;
                let byte = self.data[(nt * k_quads + q) * nr + r];
                if (t & 3) >= 2 {
                    byte >> 4
                } else {
                    byte & 0x0F
                }
            }
        };
        let t_val = if (t & 1) == 0 { state % 3 } else { state / 3 };
        t_val as i32 - 1
    }

    /// Size of the prepacked weight buffer in bytes.
    #[inline]
    pub fn nbytes(&self) -> usize {
        self.data.len()
    }
}

/// Prepack a ternary `QuantizedTensor` in place and release the original raw
/// buffer so peak RSS does not double:
/// - `ByteStorage::Mapped`: transcodes and drops clean mmap pages via `MADV_DONTNEED`.
/// - `ByteStorage::Owned`: transcodes and frees the raw `Vec<u8>`.
pub fn prepack_ternary_tensor(weight: &mut QuantizedTensor) {
    if weight.config.scheme != QuantScheme::Ternary
        || weight.shape.len() != 2
        || weight.lut_packed.is_some()
        || weight.data.is_empty()
    {
        return;
    }
    let n = weight.shape[0];
    let k = weight.shape[1];
    if n == 0 || k == 0 {
        return;
    }
    let packed =
        LutPrepacked::pack_from_canonical(weight.data.as_slice(), n, k, weight.config.group_size);
    weight.lut_packed = Some(packed);

    // Release raw packed bytes so RSS stays flat (~2.0 bits/weight total).
    match &mut weight.data {
        ByteStorage::Mapped(region) => {
            region.release_pages(0, region.as_slice().len());
        }
        ByteStorage::Owned(vec) => {
            *vec = Vec::new();
        }
    }
}

/// Compute `pair_max = max_{p} (|x[2p]| + |x[2p+1]|)` for a single activation row.
#[inline]
fn compute_pair_max(x: &[f32], k: usize) -> f32 {
    let mut pmax = 0.0f32;
    let pairs = k / 2;
    for p in 0..pairs {
        let s = x[2 * p].abs() + x[2 * p + 1].abs();
        if s > pmax {
            pmax = s;
        }
    }
    if (k & 1) == 1 {
        let s = x[k - 1].abs();
        if s > pmax {
            pmax = s;
        }
    }
    pmax
}

/// Fill a 16-byte biased unsigned LUT (`val + 128 in [1, 255]`) for pair `(a0, a1)`.
#[inline(always)]
fn fill_pair_lut_u8(dst: &mut [u8], a0: i32, a1: i32) {
    let m0 = -a0;
    let m1 = -a1;
    dst[0] = ((m0 + m1).clamp(-127, 127) + 128) as u8;
    dst[1] = (m1.clamp(-127, 127) + 128) as u8;
    dst[2] = ((a0 + m1).clamp(-127, 127) + 128) as u8;
    dst[3] = (m0.clamp(-127, 127) + 128) as u8;
    dst[4] = 128;
    dst[5] = (a0.clamp(-127, 127) + 128) as u8;
    dst[6] = ((m0 + a1).clamp(-127, 127) + 128) as u8;
    dst[7] = (a1.clamp(-127, 127) + 128) as u8;
    dst[8] = ((a0 + a1).clamp(-127, 127) + 128) as u8;
    dst[9..16].fill(128);
}

/// Fill a 16-byte signed `i8` LUT (`val in [-127, 127]`) for pair `(a0, a1)`.
#[inline(always)]
fn fill_pair_lut_i8(dst: &mut [i8], a0: i32, a1: i32) {
    let m0 = -a0;
    let m1 = -a1;
    dst[0] = (m0 + m1).clamp(-127, 127) as i8;
    dst[1] = m1.clamp(-127, 127) as i8;
    dst[2] = (a0 + m1).clamp(-127, 127) as i8;
    dst[3] = m0.clamp(-127, 127) as i8;
    dst[4] = 0;
    dst[5] = a0.clamp(-127, 127) as i8;
    dst[6] = (m0 + a1).clamp(-127, 127) as i8;
    dst[7] = a1.clamp(-127, 127) as i8;
    dst[8] = (a0 + a1).clamp(-127, 127) as i8;
    dst[9..16].fill(0);
}

/// Build biased `u8` LUTs for `Vbmi64x16` (128 bytes per 16 k-elements).
/// Returns `act_scale` (`pair_max / 126.0`, or `0.0` for an all-zero row).
pub fn build_lut_act_vbmi(x: &[f32], k: usize, k_padded: usize, out: &mut Vec<u8>) -> f32 {
    let k_groups = k_padded / 16;
    let total = k_groups * 128;
    out.resize(total, 128);
    let pmax = compute_pair_max(x, k);
    if pmax == 0.0 || !pmax.is_finite() {
        out.fill(128);
        return 0.0;
    }
    let act_scale = pmax / 126.0;
    let inv_scale = 126.0 / pmax;

    for kg in 0..k_groups {
        let k0 = kg * 16;
        let base = kg * 128;
        // lut_lo: pairs (0,1), (2,3), (4,5), (6,7)
        for c in 0..4usize {
            let idx0 = k0 + 2 * c;
            let idx1 = idx0 + 1;
            let a0 = if idx0 < k {
                (x[idx0] * inv_scale).round() as i32
            } else {
                0
            };
            let a1 = if idx1 < k {
                (x[idx1] * inv_scale).round() as i32
            } else {
                0
            };
            fill_pair_lut_u8(&mut out[base + c * 16..base + (c + 1) * 16], a0, a1);
        }
        // lut_hi: pairs (8,9), (10,11), (12,13), (14,15)
        for c in 0..4usize {
            let idx0 = k0 + 8 + 2 * c;
            let idx1 = idx0 + 1;
            let a0 = if idx0 < k {
                (x[idx0] * inv_scale).round() as i32
            } else {
                0
            };
            let a1 = if idx1 < k {
                (x[idx1] * inv_scale).round() as i32
            } else {
                0
            };
            fill_pair_lut_u8(
                &mut out[base + 64 + c * 16..base + 64 + (c + 1) * 16],
                a0,
                a1,
            );
        }
    }
    act_scale
}

/// Build signed `i8` LUTs for `TileNx4` (32 bytes per 4 k-elements).
/// Returns `act_scale` (`pair_max / 126.0`, or `0.0` for an all-zero row).
pub fn build_lut_act_signed(x: &[f32], k: usize, k_padded: usize, out: &mut Vec<i8>) -> f32 {
    let k_quads = k_padded / 4;
    let total = k_quads * 32;
    out.resize(total, 0);
    let pmax = compute_pair_max(x, k);
    if pmax == 0.0 || !pmax.is_finite() {
        out.fill(0);
        return 0.0;
    }
    let act_scale = pmax / 126.0;
    let inv_scale = 126.0 / pmax;

    for q in 0..k_quads {
        let k0 = q * 4;
        let base = q * 32;
        let a0 = if k0 < k {
            (x[k0] * inv_scale).round() as i32
        } else {
            0
        };
        let a1 = if k0 + 1 < k {
            (x[k0 + 1] * inv_scale).round() as i32
        } else {
            0
        };
        let a2 = if k0 + 2 < k {
            (x[k0 + 2] * inv_scale).round() as i32
        } else {
            0
        };
        let a3 = if k0 + 3 < k {
            (x[k0 + 3] * inv_scale).round() as i32
        } else {
            0
        };
        fill_pair_lut_i8(&mut out[base..base + 16], a0, a1);
        fill_pair_lut_i8(&mut out[base + 16..base + 32], a2, a3);
    }
    act_scale
}

/// Scalar reference for one tile at `m == 1`.
pub fn lut_tile_scalar_m1(
    luts_vbmi: Option<&[u8]>,
    luts_signed: Option<&[i8]>,
    act_scale: f32,
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out_tile: &mut [f32],
    tile_idx: usize,
) {
    let n = packed.n;
    let k = packed.k;
    let nr = packed.layout.nr();
    let j_start = tile_idx * nr;
    let width = out_tile.len();
    let mode = ternary_scale_mode(weight, n, k);
    let mut acc = vec![0i32; width];

    match packed.layout {
        LutLayout::Vbmi64x16 => {
            let luts = luts_vbmi.expect("vbmi luts");
            let k_groups = packed.k_padded / 16;
            let tile_base = tile_idx * k_groups * 256;
            let dot_range = |g0: usize, g1: usize, acc: &mut [i32]| {
                acc.fill(0);
                for kg in g0..g1 {
                    let lp = &luts[kg * 128..(kg + 1) * 128];
                    let wp = &packed.data[tile_base + kg * 256..tile_base + (kg + 1) * 256];
                    for (jj, slot) in acc.iter_mut().enumerate() {
                        let st = jj / 16;
                        let r = jj % 16;
                        let bbase = st * 64 + r * 4;
                        let mut s = 0i32;
                        for c in 0..4usize {
                            let byte = wp[bbase + c];
                            s += lp[c * 16 + (byte & 0x0F) as usize] as i32;
                            s += lp[64 + c * 16 + (byte >> 4) as usize] as i32;
                        }
                        *slot += s;
                    }
                }
                let bias = ((g1 - g0) * 1024) as i32;
                for slot in acc.iter_mut() {
                    *slot -= bias;
                }
            };
            match mode {
                ScaleMode::Grouped | ScaleMode::GroupedShared => {
                    let gs = weight.config.group_size;
                    let g_per_grp = gs / 16;
                    let num_groups = k.div_ceil(gs);
                    for grp in 0..num_groups {
                        let g0 = grp * g_per_grp;
                        let g1 = (g0 + g_per_grp).min(k_groups);
                        dot_range(g0, g1, &mut acc);
                        write_ternary_i8_scales(
                            &acc,
                            out_tile,
                            weight,
                            j_start,
                            n,
                            k,
                            act_scale,
                            Some(grp),
                            grp > 0,
                        );
                    }
                    if matches!(mode, ScaleMode::Grouped) {
                        for slot in out_tile.iter_mut() {
                            *slot *= act_scale;
                        }
                    }
                }
                _ => {
                    dot_range(0, k_groups, &mut acc);
                    write_ternary_i8_scales(
                        &acc, out_tile, weight, j_start, n, k, act_scale, None, false,
                    );
                }
            }
        }
        LutLayout::TileNx4 { nr } => {
            let luts = luts_signed.expect("signed luts");
            let k_quads = packed.k_padded / 4;
            let tile_base = tile_idx * k_quads * nr;
            let dot_range = |q0: usize, q1: usize, acc: &mut [i32]| {
                acc.fill(0);
                for q in q0..q1 {
                    let lp = &luts[q * 32..(q + 1) * 32];
                    let wp = &packed.data[tile_base + q * nr..tile_base + (q + 1) * nr];
                    for (jj, slot) in acc.iter_mut().enumerate() {
                        let byte = wp[jj];
                        *slot += lp[(byte & 0x0F) as usize] as i32
                            + lp[16 + (byte >> 4) as usize] as i32;
                    }
                }
            };
            match mode {
                ScaleMode::Grouped | ScaleMode::GroupedShared => {
                    let gs = weight.config.group_size;
                    let q_per_grp = gs / 4;
                    let num_groups = k.div_ceil(gs);
                    for grp in 0..num_groups {
                        let q0 = grp * q_per_grp;
                        let q1 = (q0 + q_per_grp).min(k_quads);
                        dot_range(q0, q1, &mut acc);
                        write_ternary_i8_scales(
                            &acc,
                            out_tile,
                            weight,
                            j_start,
                            n,
                            k,
                            act_scale,
                            Some(grp),
                            grp > 0,
                        );
                    }
                    if matches!(mode, ScaleMode::Grouped) {
                        for slot in out_tile.iter_mut() {
                            *slot *= act_scale;
                        }
                    }
                }
                _ => {
                    dot_range(0, k_quads, &mut acc);
                    write_ternary_i8_scales(
                        &acc, out_tile, weight, j_start, n, k, act_scale, None, false,
                    );
                }
            }
        }
    }
}

/// Dispatch one tile at `m == 1` to the best SIMD LUT kernel, falling back to scalar.
#[inline]
fn dispatch_lut_tile_m1(
    luts_vbmi: Option<&[u8]>,
    luts_signed: Option<&[i8]>,
    act_scale: f32,
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out_tile: &mut [f32],
    tile_idx: usize,
) {
    if simd::lut_tile_m1(
        luts_vbmi,
        luts_signed,
        act_scale,
        weight,
        packed,
        out_tile,
        tile_idx,
    ) {
        return;
    }
    lut_tile_scalar_m1(
        luts_vbmi,
        luts_signed,
        act_scale,
        weight,
        packed,
        out_tile,
        tile_idx,
    );
}

/// Dispatch one tile at `m > 1` to the best SIMD LUT kernel, falling back to scalar.
#[allow(clippy::too_many_arguments)]
#[inline]
fn dispatch_lut_tile_multi_m(
    luts_vbmi: Option<&[u8]>,
    luts_signed: Option<&[i8]>,
    act_scales: &[f32],
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out: &mut [f32],
    m: usize,
    n: usize,
    tile_idx: usize,
) {
    if simd::lut_tile_multi_m(
        luts_vbmi,
        luts_signed,
        act_scales,
        weight,
        packed,
        out,
        m,
        n,
        tile_idx,
    ) {
        return;
    }
    let nr = packed.layout.nr();
    let j_start = tile_idx * nr;
    let j_end = (j_start + nr).min(n);
    match packed.layout {
        LutLayout::Vbmi64x16 => {
            let row_len = (packed.k_padded / 16) * 128;
            let all = luts_vbmi.expect("vbmi luts");
            for (i, &scale) in act_scales.iter().enumerate().take(m) {
                lut_tile_scalar_m1(
                    Some(&all[i * row_len..(i + 1) * row_len]),
                    None,
                    scale,
                    weight,
                    packed,
                    &mut out[i * n + j_start..i * n + j_end],
                    tile_idx,
                );
            }
        }
        LutLayout::TileNx4 { .. } => {
            let row_len = (packed.k_padded / 4) * 32;
            let all = luts_signed.expect("signed luts");
            for (i, &scale) in act_scales.iter().enumerate().take(m) {
                lut_tile_scalar_m1(
                    None,
                    Some(&all[i * row_len..(i + 1) * row_len]),
                    scale,
                    weight,
                    packed,
                    &mut out[i * n + j_start..i * n + j_end],
                    tile_idx,
                );
            }
        }
    }
}

/// Apply sparse FP32 outlier correction using `LutPrepacked::get_weight` when
/// raw `weight.data` was released.
fn apply_lut_outlier_correction(
    out: &mut [f32],
    input: &[f32],
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    m: usize,
    k: usize,
    n: usize,
) {
    let outliers = match &weight.outliers {
        Some(o) if !o.indices.is_empty() => o,
        _ => return,
    };
    let gs = weight.config.group_size;
    #[allow(clippy::manual_checked_ops)]
    let num_groups = if gs > 0 { k.div_ceil(gs) } else { 1 };
    let shared_group = gs > 0 && weight.scales.len() == num_groups;
    let per_neuron = gs == 0 && weight.scales.len() == n;

    for i in 0..m {
        let x_row = &input[i * k..(i + 1) * k];
        let o_row = &mut out[i * n..(i + 1) * n];
        for (&flat_idx, &exact_w) in outliers.indices.iter().zip(outliers.values.iter()) {
            let idx = flat_idx as usize;
            let j = idx / k;
            let t = idx % k;
            let w_scale = if let Some(grp) = t.checked_div(gs) {
                if shared_group {
                    weight.scales[grp]
                } else {
                    weight.scales[j * num_groups + grp]
                }
            } else if per_neuron {
                weight.scales[j]
            } else {
                weight.scales[0]
            };
            let tern_w = packed.get_weight(j, t) as f32 * w_scale;
            o_row[j] += x_row[t] * (exact_w - tern_w);
        }
    }
}

/// Single-projection prepacked LUT matmul (`[m, k] x [n, k]^T -> [m, n]`).
pub fn lut_matmul(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let packed = weight
        .lut_packed
        .as_ref()
        .expect("lut_matmul requires prepacked weight");
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let nr = packed.layout.nr();
    let n_tiles = packed.n_padded / nr;
    let nthreads = rayon::current_num_threads();
    let parallel = n_tiles > 1 && nthreads > 1 && m * n * k >= 32_768;

    if m == 1 {
        match packed.layout {
            LutLayout::Vbmi64x16 => {
                SCRATCH_VBMI.with(|cell| {
                    let mut luts = cell.borrow_mut();
                    let act_scale = build_lut_act_vbmi(input, k, packed.k_padded, &mut luts);
                    let luts_slice = luts.as_slice();
                    if parallel {
                        let tiles_per_chunk = n_tiles.div_ceil(nthreads);
                        out[..n]
                            .par_chunks_mut(tiles_per_chunk * nr)
                            .enumerate()
                            .for_each(|(ci, chunk)| {
                                let t0 = ci * tiles_per_chunk;
                                for (local_ti, out_tile) in chunk.chunks_mut(nr).enumerate() {
                                    dispatch_lut_tile_m1(
                                        Some(luts_slice),
                                        None,
                                        act_scale,
                                        weight,
                                        packed,
                                        out_tile,
                                        t0 + local_ti,
                                    );
                                }
                            });
                    } else {
                        for (ti, out_tile) in out[..n].chunks_mut(nr).enumerate() {
                            dispatch_lut_tile_m1(
                                Some(luts_slice),
                                None,
                                act_scale,
                                weight,
                                packed,
                                out_tile,
                                ti,
                            );
                        }
                    }
                });
            }
            LutLayout::TileNx4 { .. } => {
                SCRATCH_SIGNED.with(|cell| {
                    let mut luts = cell.borrow_mut();
                    let act_scale = build_lut_act_signed(input, k, packed.k_padded, &mut luts);
                    let luts_slice = luts.as_slice();
                    if parallel {
                        let tiles_per_chunk = n_tiles.div_ceil(nthreads);
                        out[..n]
                            .par_chunks_mut(tiles_per_chunk * nr)
                            .enumerate()
                            .for_each(|(ci, chunk)| {
                                let t0 = ci * tiles_per_chunk;
                                for (local_ti, out_tile) in chunk.chunks_mut(nr).enumerate() {
                                    dispatch_lut_tile_m1(
                                        None,
                                        Some(luts_slice),
                                        act_scale,
                                        weight,
                                        packed,
                                        out_tile,
                                        t0 + local_ti,
                                    );
                                }
                            });
                    } else {
                        for (ti, out_tile) in out[..n].chunks_mut(nr).enumerate() {
                            dispatch_lut_tile_m1(
                                None,
                                Some(luts_slice),
                                act_scale,
                                weight,
                                packed,
                                out_tile,
                                ti,
                            );
                        }
                    }
                });
            }
        }
    } else {
        // Multi-token path (batch-4, prefill): build all m row LUTs once, then
        // parallelize across output tiles with MR=4 weight reuse!
        let out_addr = out.as_mut_ptr() as usize;
        match packed.layout {
            LutLayout::Vbmi64x16 => {
                let row_len = (packed.k_padded / 16) * 128;
                let mut luts_all = vec![128u8; m * row_len];
                let mut scales = vec![0.0f32; m];
                let mut row_tmp = Vec::with_capacity(row_len);
                for i in 0..m {
                    scales[i] = build_lut_act_vbmi(
                        &input[i * k..(i + 1) * k],
                        k,
                        packed.k_padded,
                        &mut row_tmp,
                    );
                    luts_all[i * row_len..(i + 1) * row_len].copy_from_slice(&row_tmp);
                }
                if parallel {
                    (0..n_tiles).into_par_iter().for_each(|ti| {
                        // SAFETY: each tile `ti` writes disjoint columns `[ti*nr .. min((ti+1)*nr, n))`
                        // across rows `0..m`.
                        let out_slice =
                            unsafe { std::slice::from_raw_parts_mut(out_addr as *mut f32, m * n) };
                        dispatch_lut_tile_multi_m(
                            Some(&luts_all),
                            None,
                            &scales,
                            weight,
                            packed,
                            out_slice,
                            m,
                            n,
                            ti,
                        );
                    });
                } else {
                    for ti in 0..n_tiles {
                        dispatch_lut_tile_multi_m(
                            Some(&luts_all),
                            None,
                            &scales,
                            weight,
                            packed,
                            out,
                            m,
                            n,
                            ti,
                        );
                    }
                }
            }
            LutLayout::TileNx4 { .. } => {
                let row_len = (packed.k_padded / 4) * 32;
                let mut luts_all = vec![0i8; m * row_len];
                let mut scales = vec![0.0f32; m];
                let mut row_tmp = Vec::with_capacity(row_len);
                for i in 0..m {
                    scales[i] = build_lut_act_signed(
                        &input[i * k..(i + 1) * k],
                        k,
                        packed.k_padded,
                        &mut row_tmp,
                    );
                    luts_all[i * row_len..(i + 1) * row_len].copy_from_slice(&row_tmp);
                }
                if parallel {
                    (0..n_tiles).into_par_iter().for_each(|ti| {
                        let out_slice =
                            unsafe { std::slice::from_raw_parts_mut(out_addr as *mut f32, m * n) };
                        dispatch_lut_tile_multi_m(
                            None,
                            Some(&luts_all),
                            &scales,
                            weight,
                            packed,
                            out_slice,
                            m,
                            n,
                            ti,
                        );
                    });
                } else {
                    for ti in 0..n_tiles {
                        dispatch_lut_tile_multi_m(
                            None,
                            Some(&luts_all),
                            &scales,
                            weight,
                            packed,
                            out,
                            m,
                            n,
                            ti,
                        );
                    }
                }
            }
        }
    }

    if weight.outliers.is_some() {
        apply_lut_outlier_correction(out, input, weight, packed, m, k, n);
    }
}

/// Co-scheduled multi-projection prepacked LUT matmul: builds the activation
/// LUT ONCE for the shared input and dispatches all output tiles across all
/// projections in a single Rayon parallel barrier.
pub fn lut_matmul_multi(
    input: &[f32],
    projs: &mut [(&QuantizedTensor, &mut [f32])],
    m: usize,
    k: usize,
) {
    if projs.is_empty() || m == 0 || k == 0 {
        return;
    }
    if projs.len() == 1 {
        let n = projs[0].0.shape[0];
        lut_matmul(input, projs[0].0, projs[0].1, m, k, n);
        return;
    }

    let first_packed = projs[0].0.lut_packed.as_ref().expect("lut_packed");
    let layout = first_packed.layout;
    let k_padded = first_packed.k_padded;
    let same_layout = projs.iter().all(|(w, _)| {
        w.lut_packed
            .as_ref()
            .is_some_and(|p| p.layout == layout && p.k_padded == k_padded)
    });
    if !same_layout {
        for (w, out) in projs.iter_mut() {
            let n = w.shape[0];
            lut_matmul(input, w, out, m, k, n);
        }
        return;
    }

    let nr = layout.nr();
    // Build a flat list of (proj_idx, tile_idx) tasks across all projections.
    let mut tile_ranges: Vec<(usize, usize)> = Vec::with_capacity(projs.len());
    let mut total_tiles = 0usize;
    for (w, _) in projs.iter() {
        let p = w.lut_packed.as_ref().unwrap();
        let nt = p.n_padded / nr;
        tile_ranges.push((total_tiles, total_tiles + nt));
        total_tiles += nt;
    }

    let out_ptrs: Vec<(usize, usize)> = projs
        .iter_mut()
        .map(|(w, o)| (o.as_mut_ptr() as usize, w.shape[0]))
        .collect();
    let weights: Vec<&QuantizedTensor> = projs.iter().map(|(w, _)| *w).collect();

    let nthreads = rayon::current_num_threads();
    let parallel = total_tiles > 1 && nthreads > 1;

    if m == 1 {
        match layout {
            LutLayout::Vbmi64x16 => {
                SCRATCH_VBMI.with(|cell| {
                    let mut luts = cell.borrow_mut();
                    let act_scale = build_lut_act_vbmi(input, k, k_padded, &mut luts);
                    let luts_slice = luts.as_slice();
                    let run_global_tile = |gt: usize| {
                        let pi = tile_ranges
                            .iter()
                            .position(|&(s, e)| gt >= s && gt < e)
                            .unwrap();
                        let ti = gt - tile_ranges[pi].0;
                        let (ptr, n) = out_ptrs[pi];
                        let j0 = ti * nr;
                        let j1 = (j0 + nr).min(n);
                        let out_tile = unsafe {
                            std::slice::from_raw_parts_mut((ptr as *mut f32).add(j0), j1 - j0)
                        };
                        let w = weights[pi];
                        dispatch_lut_tile_m1(
                            Some(luts_slice),
                            None,
                            act_scale,
                            w,
                            w.lut_packed.as_ref().unwrap(),
                            out_tile,
                            ti,
                        );
                    };
                    if parallel {
                        let chunks = nthreads.min(total_tiles);
                        (0..chunks).into_par_iter().for_each(|ci| {
                            let gt0 = (total_tiles * ci) / chunks;
                            let gt1 = (total_tiles * (ci + 1)) / chunks;
                            for gt in gt0..gt1 {
                                run_global_tile(gt);
                            }
                        });
                    } else {
                        for gt in 0..total_tiles {
                            run_global_tile(gt);
                        }
                    }
                });
            }
            LutLayout::TileNx4 { .. } => {
                SCRATCH_SIGNED.with(|cell| {
                    let mut luts = cell.borrow_mut();
                    let act_scale = build_lut_act_signed(input, k, k_padded, &mut luts);
                    let luts_slice = luts.as_slice();
                    let run_global_tile = |gt: usize| {
                        let pi = tile_ranges
                            .iter()
                            .position(|&(s, e)| gt >= s && gt < e)
                            .unwrap();
                        let ti = gt - tile_ranges[pi].0;
                        let (ptr, n) = out_ptrs[pi];
                        let j0 = ti * nr;
                        let j1 = (j0 + nr).min(n);
                        let out_tile = unsafe {
                            std::slice::from_raw_parts_mut((ptr as *mut f32).add(j0), j1 - j0)
                        };
                        let w = weights[pi];
                        dispatch_lut_tile_m1(
                            None,
                            Some(luts_slice),
                            act_scale,
                            w,
                            w.lut_packed.as_ref().unwrap(),
                            out_tile,
                            ti,
                        );
                    };
                    if parallel {
                        let chunks = nthreads.min(total_tiles);
                        (0..chunks).into_par_iter().for_each(|ci| {
                            let gt0 = (total_tiles * ci) / chunks;
                            let gt1 = (total_tiles * (ci + 1)) / chunks;
                            for gt in gt0..gt1 {
                                run_global_tile(gt);
                            }
                        });
                    } else {
                        for gt in 0..total_tiles {
                            run_global_tile(gt);
                        }
                    }
                });
            }
        }
    } else {
        match layout {
            LutLayout::Vbmi64x16 => {
                let row_len = (k_padded / 16) * 128;
                let mut luts_all = vec![128u8; m * row_len];
                let mut scales = vec![0.0f32; m];
                let mut row_tmp = Vec::with_capacity(row_len);
                for i in 0..m {
                    scales[i] =
                        build_lut_act_vbmi(&input[i * k..(i + 1) * k], k, k_padded, &mut row_tmp);
                    luts_all[i * row_len..(i + 1) * row_len].copy_from_slice(&row_tmp);
                }
                let run_global_tile = |gt: usize| {
                    let pi = tile_ranges
                        .iter()
                        .position(|&(s, e)| gt >= s && gt < e)
                        .unwrap();
                    let ti = gt - tile_ranges[pi].0;
                    let (ptr, n) = out_ptrs[pi];
                    let out_slice =
                        unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, m * n) };
                    let w = weights[pi];
                    dispatch_lut_tile_multi_m(
                        Some(&luts_all),
                        None,
                        &scales,
                        w,
                        w.lut_packed.as_ref().unwrap(),
                        out_slice,
                        m,
                        n,
                        ti,
                    );
                };
                if parallel {
                    let chunks = nthreads.min(total_tiles);
                    (0..chunks).into_par_iter().for_each(|ci| {
                        let gt0 = (total_tiles * ci) / chunks;
                        let gt1 = (total_tiles * (ci + 1)) / chunks;
                        for gt in gt0..gt1 {
                            run_global_tile(gt);
                        }
                    });
                } else {
                    for gt in 0..total_tiles {
                        run_global_tile(gt);
                    }
                }
            }
            LutLayout::TileNx4 { .. } => {
                let row_len = (k_padded / 4) * 32;
                let mut luts_all = vec![0i8; m * row_len];
                let mut scales = vec![0.0f32; m];
                let mut row_tmp = Vec::with_capacity(row_len);
                for i in 0..m {
                    scales[i] =
                        build_lut_act_signed(&input[i * k..(i + 1) * k], k, k_padded, &mut row_tmp);
                    luts_all[i * row_len..(i + 1) * row_len].copy_from_slice(&row_tmp);
                }
                let run_global_tile = |gt: usize| {
                    let pi = tile_ranges
                        .iter()
                        .position(|&(s, e)| gt >= s && gt < e)
                        .unwrap();
                    let ti = gt - tile_ranges[pi].0;
                    let (ptr, n) = out_ptrs[pi];
                    let out_slice =
                        unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, m * n) };
                    let w = weights[pi];
                    dispatch_lut_tile_multi_m(
                        None,
                        Some(&luts_all),
                        &scales,
                        w,
                        w.lut_packed.as_ref().unwrap(),
                        out_slice,
                        m,
                        n,
                        ti,
                    );
                };
                if parallel {
                    let chunks = nthreads.min(total_tiles);
                    (0..chunks).into_par_iter().for_each(|ci| {
                        let gt0 = (total_tiles * ci) / chunks;
                        let gt1 = (total_tiles * (ci + 1)) / chunks;
                        for gt in gt0..gt1 {
                            run_global_tile(gt);
                        }
                    });
                } else {
                    for gt in 0..total_tiles {
                        run_global_tile(gt);
                    }
                }
            }
        }
    }

    for (w, out) in projs.iter_mut() {
        if w.outliers.is_some() {
            let n = w.shape[0];
            apply_lut_outlier_correction(out, input, w, w.lut_packed.as_ref().unwrap(), m, k, n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ternary::quantize_ternary_with_config;
    use crate::QuantConfig;
    use bitllm_tensor::Tensor;

    #[test]
    fn pack_unpack_roundtrip_all_layouts_and_odd_dims() {
        for &(n, k) in &[(64, 64), (17, 13), (65, 33), (128, 128), (3, 5)] {
            let w_data: Vec<f32> = (0..n * k)
                .map(|i| match i % 5 {
                    0 => 1.0,
                    1 => -1.0,
                    2 => 0.0,
                    3 => 0.8,
                    _ => -0.9,
                })
                .collect();
            let wt = Tensor::from_slice(&w_data, &[n, k]);
            let qt = quantize_ternary_with_config(&wt, &QuantConfig::ternary_bitnet());
            for layout in [
                LutLayout::Vbmi64x16,
                LutLayout::TileNx4 { nr: 64 },
                LutLayout::TileNx4 { nr: 32 },
                LutLayout::TileNx4 { nr: 16 },
            ] {
                let packed = LutPrepacked::pack_with_layout(qt.data.as_slice(), n, k, layout);
                let unpacked = packed.unpack_to_canonical();
                assert_eq!(unpacked.len(), qt.data.len());
                // Compare decoded weights (zero state can be 10 or 11).
                for j in 0..n {
                    for t in 0..k {
                        let b1 = qt.data[(t / 4) * n + j];
                        let b2 = unpacked[(t / 4) * n + j];
                        let w1 = crate::simd::tern_from_2bit((b1 >> ((t % 4) * 2)) & 3);
                        let w2 = crate::simd::tern_from_2bit((b2 >> ((t % 4) * 2)) & 3);
                        assert_eq!(w1, w2, "mismatch at ({j},{t}) for {layout:?} ({n}x{k})");
                        assert_eq!(packed.get_weight(j, t), w1);
                    }
                }
            }
        }
    }

    #[test]
    fn lut_matches_scalar_and_int8_all_layouts_and_scale_modes() {
        let shapes = [(64, 64), (128, 128), (576, 576), (17, 13), (65, 33)];
        let configs = [
            QuantConfig::ternary_bitnet(),
            QuantConfig::ternary_grouped(64),
            QuantConfig::ternary_grouped(16),
            QuantConfig::ternary_grouped(4),
        ];
        for &(n, k) in &shapes {
            let w_data: Vec<f32> = (0..n * k)
                .map(|i| (((i * 37 + 11) % 23) as f32 - 11.0) / 11.0)
                .collect();
            let wt = Tensor::from_slice(&w_data, &[n, k]);
            for cfg in &configs {
                let mut qt_ref = quantize_ternary_with_config(&wt, cfg);
                let mut qt_lut = qt_ref.clone();
                qt_lut.prepack_lut();

                for &m in &[1usize, 4, 8] {
                    let x: Vec<f32> = (0..m * k)
                        .map(|i| (((i * 19 + 5) % 29) as f32 - 14.0) / 7.0)
                        .collect();
                    let mut out_ref = vec![0.0f32; m * n];
                    let mut out_lut = vec![0.0f32; m * n];
                    let mut out_scalar = vec![0.0f32; m * n];

                    with_ternary_kernel_mode(TernaryKernelMode::Int8, || {
                        crate::qmatmul::fused_ternary_int8_matmul(
                            &x,
                            &qt_ref,
                            &mut out_ref,
                            m,
                            k,
                            n,
                        );
                    });
                    with_ternary_kernel_mode(TernaryKernelMode::Lut, || {
                        lut_matmul(&x, &qt_lut, &mut out_lut, m, k, n);
                    });
                    crate::simd::with_scalar_kernels(|| {
                        lut_matmul(&x, &qt_lut, &mut out_scalar, m, k, n);
                    });

                    // 1. SIMD LUT must match scalar LUT bit-for-bit (or within 1e-4 float assoc)
                    let mut max_simd_diff = 0.0f32;
                    for (&a, &b) in out_lut.iter().zip(out_scalar.iter()) {
                        let d = (a - b).abs();
                        if d > max_simd_diff {
                            max_simd_diff = d;
                        }
                    }
                    assert!(
                        max_simd_diff < 1e-3,
                        "SIMD vs scalar LUT mismatch {max_simd_diff} for ({n}x{k}, m={m}, gs={})",
                        cfg.group_size
                    );

                    // 2. LUT vs legacy INT8 VNNI must have high cosine similarity (> 0.995)
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    for (&a, &b) in out_ref.iter().zip(out_lut.iter()) {
                        dot += a as f64 * b as f64;
                        na += (a as f64).powi(2);
                        nb += (b as f64).powi(2);
                    }
                    let cos = if na > 0.0 && nb > 0.0 {
                        dot / (na.sqrt() * nb.sqrt())
                    } else {
                        1.0
                    };
                    assert!(
                        cos > 0.995,
                        "LUT vs INT8 cosine sim {cos:.6} too low for ({n}x{k}, m={m}, gs={})",
                        cfg.group_size
                    );
                }
                let _ = &mut qt_ref;
            }
        }
    }

    #[test]
    fn lut_overflow_safety_extreme_activations() {
        // Worst-case: K=2048 (> 128 pairs = i16 flush boundary), all activations +1e4, all weights +1
        let n = 64;
        let k = 2048;
        let wt = Tensor::from_slice(&vec![1.0f32; n * k], &[n, k]);
        let mut qt = quantize_ternary_with_config(&wt, &QuantConfig::ternary_bitnet());
        for layout in [
            LutLayout::Vbmi64x16,
            LutLayout::TileNx4 { nr: 64 },
            LutLayout::TileNx4 { nr: 32 },
            LutLayout::TileNx4 { nr: 16 },
        ] {
            let mut qt_l = qt.clone();
            qt_l.lut_packed = Some(LutPrepacked::pack_with_layout(
                qt.data.as_slice(),
                n,
                k,
                layout,
            ));
            let x = vec![10_000.0f32; k];
            let mut out = vec![0.0f32; n];
            lut_matmul(&x, &qt_l, &mut out, 1, k, n);
            let expected = (k as f32) * 10_000.0;
            for &v in &out {
                assert!(v.is_finite(), "non-finite output for {layout:?}");
                let rel = (v - expected).abs() / expected;
                assert!(
                    rel < 0.02,
                    "overflow/accuracy error for {layout:?}: got {v}, expected {expected}"
                );
            }
        }
        let _ = &mut qt;
    }

    #[test]
    fn lut_multi_proj_matches_single_proj() {
        let k = 256;
        let ns = [128usize, 64, 192];
        let mut qts: Vec<QuantizedTensor> = ns
            .iter()
            .enumerate()
            .map(|(idx, &n)| {
                let w: Vec<f32> = (0..n * k)
                    .map(|i| (((i * (idx + 17) + 3) % 19) as f32 - 9.0) / 9.0)
                    .collect();
                let mut qt = quantize_ternary_with_config(
                    &Tensor::from_slice(&w, &[n, k]),
                    &QuantConfig::ternary_grouped(64),
                );
                qt.prepack_lut();
                qt
            })
            .collect();
        for &m in &[1usize, 4] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
            let mut singles: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0f32; m * n]).collect();
            for (qt, out) in qts.iter().zip(singles.iter_mut()) {
                lut_matmul(&x, qt, out, m, k, qt.shape[0]);
            }
            let mut multis: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0f32; m * n]).collect();
            {
                let mut projs: Vec<(&QuantizedTensor, &mut [f32])> = qts
                    .iter()
                    .zip(multis.iter_mut())
                    .map(|(q, o)| (q, o.as_mut_slice()))
                    .collect();
                lut_matmul_multi(&x, &mut projs, m, k);
            }
            for (s, mu) in singles.iter().zip(multis.iter()) {
                assert_eq!(s, mu, "multi-proj mismatch for m={m}");
            }
        }
        let _ = &mut qts;
    }

    #[test]
    fn lut_backend_parity_avx512_avx2_scalar() {
        let n = 131;
        let k = 147;
        let w_data: Vec<f32> = (0..n * k)
            .map(|i| (((i * 41 + 7) % 17) as f32 - 8.0) / 8.0)
            .collect();
        let wt = Tensor::from_slice(&w_data, &[n, k]);
        let qt = quantize_ternary_with_config(&wt, &QuantConfig::ternary_grouped(16));
        let x: Vec<f32> = (0..4 * k)
            .map(|i| (((i * 13 + 3) % 23) as f32 - 11.0) / 5.0)
            .collect();

        for layout in [
            LutLayout::Vbmi64x16,
            LutLayout::TileNx4 { nr: 64 },
            LutLayout::TileNx4 { nr: 32 },
            LutLayout::TileNx4 { nr: 16 },
        ] {
            let mut qt_l = qt.clone();
            qt_l.lut_packed = Some(LutPrepacked::pack_with_layout(
                qt.data.as_slice(),
                n,
                k,
                layout,
            ));
            for &m in &[1usize, 4] {
                let mut out_simd = vec![0.0f32; m * n];
                let mut out_scalar = vec![0.0f32; m * n];
                lut_matmul(&x[..m * k], &qt_l, &mut out_simd, m, k, n);
                crate::simd::with_scalar_kernels(|| {
                    lut_matmul(&x[..m * k], &qt_l, &mut out_scalar, m, k, n);
                });
                for (idx, (&a, &b)) in out_simd.iter().zip(out_scalar.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-3,
                        "mismatch at {idx} for {layout:?} m={m}: simd={a} scalar={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn lut_per_neuron_and_outliers_after_raw_drop() {
        let n = 70;
        let k = 80;
        let w_data: Vec<f32> = (0..n * k)
            .map(|i| {
                if i % 97 == 0 {
                    15.0 // sparse outlier
                } else {
                    (((i * 29 + 3) % 11) as f32 - 5.0) / 5.0
                }
            })
            .collect();
        let wt = Tensor::from_slice(&w_data, &[n, k]);
        let cfg = QuantConfig::ternary_with_outliers(0.02);
        let qt_ref = quantize_ternary_with_config(&wt, &cfg);
        let mut qt_lut = qt_ref.clone();
        qt_lut.prepack_lut();
        assert!(
            qt_lut.data.is_empty(),
            "owned raw data should be released after prepack"
        );
        assert!(qt_lut.nbytes() > 0, "nbytes should report prepacked size");

        let x: Vec<f32> = (0..k).map(|i| ((i % 7) as f32 - 3.0) * 0.4).collect();
        let mut out_ref = vec![0.0f32; n];
        let mut out_lut = vec![0.0f32; n];
        with_ternary_kernel_mode(TernaryKernelMode::Int8, || {
            crate::qmatmul::fused_ternary_int8_matmul(&x, &qt_ref, &mut out_ref, 1, k, n);
        });
        lut_matmul(&x, &qt_lut, &mut out_lut, 1, k, n);

        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in out_ref.iter().zip(out_lut.iter()) {
            dot += a as f64 * b as f64;
            na += (a as f64).powi(2);
            nb += (b as f64).powi(2);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.995, "outlier LUT cosine sim too low: {cos}");

        // Verify dequantize still works after raw data was released
        let dq_ref = crate::ternary::ternary_dequantize(&qt_ref);
        let dq_lut = crate::ternary::ternary_dequantize(&qt_lut);
        assert_eq!(dq_ref.as_f32_slice(), dq_lut.as_f32_slice());
    }
}
