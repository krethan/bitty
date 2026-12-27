//! Dynamic INT8 activation quantization for W1A8 / W4A8 matmul.
//!
//! Symmetric absmax scaling maps each token (or token×group) onto
//! `[-127, 127]`. A zero row uses scale `1.0` so the inverse stays finite.
//! Quantized values are stored as packed `i8` and reused across every output
//! column of the subsequent integer GEMM.
//!
//! When the x86 kernels use unsigned-shifted `u8 × i8` dots (`vpdpbusd` /
//! `vpmaddubsw`), the per-group sums of the `i8` activations are precomputed
//! so the zero-point correction is a single subtract per output column.
//!
//! Environment:
//! - `BITTY_ACT_QUANT=fp32|int8|auto` (default `auto`: hybrid dispatch —
//!   INT8 integer SIMD for single-token decode, FP32 panel kernels for
//!   prefill and multi-token batches).
//! - `BITTY_ACT_QUANT_MAX_M` optional auto-mode token cutoff (default `1`).

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

/// Auto mode uses INT8 kernels when the matmul row count `m` is at most this
/// value. Measured on AVX-512 VNNI: INT8 wins single-token decode on
/// `BitNet-b1.58-2B-4T`; FP32 panel kernels win prefill (`m ≥ 16`) and
/// SmolLM2 batch-4.
pub const AUTO_INT8_MAX_M: usize = 1;

const MODE_UNSET: u8 = 255;
const MODE_FP32: u8 = 0;
const MODE_INT8: u8 = 1;
const MODE_AUTO: u8 = 2;

static MODE_OVERRIDE: AtomicU8 = AtomicU8::new(MODE_UNSET);

thread_local! {
    static MODE_TLS: Cell<Option<ActQuantMode>> = const { Cell::new(None) };
}

/// How activations are scaled before the integer kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActQuantGranularity {
    /// One absmax scale per token / row.
    PerToken,
    /// One absmax scale per token and weight-group.
    PerGroup,
}

/// Packed INT8 activations for `m` rows of length `k`.
#[derive(Clone, Debug)]
pub struct QuantizedActs {
    /// Row-major `i8` values, length `m * k`.
    pub q: Vec<i8>,
    /// Per-row (or per-row-per-group) dequant scales `max(|x|) / 127`.
    pub scales: Vec<f32>,
    /// Inverse of [`Self::scales`].
    pub inv_scales: Vec<f32>,
    /// `sum(q[row, group])` for each activation row and weight group.
    /// Length `m * num_groups`. Used by unsigned-shifted x86 dots.
    pub group_sums: Vec<i32>,
    /// Weight-group size used for [`Self::group_sums`] (`0` → one group).
    pub weight_group_size: usize,
    /// Number of weight groups (`k.div_ceil(gs)` or `1`).
    pub num_groups: usize,
    /// Activation scale granularity.
    pub granularity: ActQuantGranularity,
    pub m: usize,
    pub k: usize,
}

impl QuantizedActs {
    /// Scale for row `i` (per-token) or `(i, g)` (per-group).
    #[inline]
    pub fn scale(&self, row: usize, group: usize) -> f32 {
        match self.granularity {
            ActQuantGranularity::PerToken => self.scales[row],
            ActQuantGranularity::PerGroup => self.scales[row * self.num_groups + group],
        }
    }

    /// Inverse scale for row `i` / group `g`.
    #[inline]
    pub fn inv_scale(&self, row: usize, group: usize) -> f32 {
        match self.granularity {
            ActQuantGranularity::PerToken => self.inv_scales[row],
            ActQuantGranularity::PerGroup => self.inv_scales[row * self.num_groups + group],
        }
    }

    /// Precomputed `sum(q)` for `(row, group)`.
    #[inline]
    pub fn group_sum(&self, row: usize, group: usize) -> i32 {
        self.group_sums[row * self.num_groups + group]
    }

    /// Quantized row `i`.
    #[inline]
    pub fn row(&self, i: usize) -> &[i8] {
        &self.q[i * self.k..i * self.k + self.k]
    }
}

/// Runtime activation-quant override from `BITTY_ACT_QUANT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActQuantMode {
    Fp32,
    Int8,
    Auto,
}

impl ActQuantMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Int8 => "int8",
            Self::Auto => "auto",
        }
    }

    /// Parse a CLI / env value (`fp32`, `int8`, or `auto`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "hybrid" => Ok(Self::Auto),
            "fp32" | "f32" | "float" => Ok(Self::Fp32),
            "int8" | "i8" | "a8" => Ok(Self::Int8),
            other => Err(format!(
                "unknown act-quant '{other}' (expected auto, int8, or fp32)"
            )),
        }
    }

    fn to_code(self) -> u8 {
        match self {
            Self::Fp32 => MODE_FP32,
            Self::Int8 => MODE_INT8,
            Self::Auto => MODE_AUTO,
        }
    }

    fn from_code(code: u8) -> Self {
        match code {
            MODE_FP32 => Self::Fp32,
            MODE_INT8 => Self::Int8,
            _ => Self::Auto,
        }
    }
}

fn requested_act_quant_env() -> ActQuantMode {
    static MODE: OnceLock<ActQuantMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let Ok(raw) = std::env::var("BITTY_ACT_QUANT") else {
            return ActQuantMode::Auto;
        };
        match ActQuantMode::parse(&raw) {
            Ok(mode) => mode,
            Err(_) => {
                log::warn!(
                    "unknown BITTY_ACT_QUANT={raw:?}; falling back to auto \
                     (expected fp32|int8|auto)"
                );
                ActQuantMode::Auto
            }
        }
    })
}

/// Override the process-wide activation mode (CLI `--act-quant`).
///
/// Takes precedence over `BITTY_ACT_QUANT`. Call once at startup before
/// inference; later calls replace the previous override.
pub fn set_act_quant_mode(mode: ActQuantMode) {
    MODE_OVERRIDE.store(mode.to_code(), Ordering::Relaxed);
}

/// Selected activation quantization mode (`fp32`, `int8`, or `auto`).
#[inline]
pub fn act_quant_mode() -> ActQuantMode {
    if let Some(mode) = MODE_TLS.with(|c| c.get()) {
        return mode;
    }
    let over = MODE_OVERRIDE.load(Ordering::Relaxed);
    if over != MODE_UNSET {
        return ActQuantMode::from_code(over);
    }
    requested_act_quant_env()
}

/// Run `f` with a thread-local activation-mode override, then restore.
pub fn with_act_quant_mode<R>(mode: ActQuantMode, f: impl FnOnce() -> R) -> R {
    let prev = MODE_TLS.with(|c| c.replace(Some(mode)));
    let out = f();
    MODE_TLS.with(|c| c.set(prev));
    out
}

/// Auto-mode INT8 cutoff: INT8 when `m <=` this value.
pub fn auto_int8_max_m() -> usize {
    static MAX_M: OnceLock<usize> = OnceLock::new();
    *MAX_M.get_or_init(|| match std::env::var("BITTY_ACT_QUANT_MAX_M") {
        Ok(raw) => raw
            .trim()
            .parse::<usize>()
            .unwrap_or(AUTO_INT8_MAX_M)
            .max(1),
        Err(_) => AUTO_INT8_MAX_M,
    })
}

/// Name of the configured activation mode (`auto`, `int8`, or `fp32`).
#[inline]
pub fn act_quant_name(layer_a8: bool) -> &'static str {
    match act_quant_mode() {
        ActQuantMode::Auto if layer_a8 => "auto",
        ActQuantMode::Auto => "fp32",
        ActQuantMode::Int8 => "int8",
        ActQuantMode::Fp32 => "fp32",
    }
}

/// Whether the integer activation path should run for a single-token (`m = 1`)
/// matmul. Prefer [`use_int8_activations_for`] at kernel dispatch sites.
#[inline]
pub fn use_int8_activations(layer_a8: bool) -> bool {
    use_int8_activations_for(layer_a8, 1)
}

/// Whether the integer activation path should run for `m` activation rows.
///
/// `BITTY_ACT_QUANT=fp32` forces the exact f32 kernels. `int8` forces A8.
/// `auto` (default) uses INT8 when `layer_a8` is set and `m` is at most
/// [`auto_int8_max_m`] (single-token decode by default), and FP32 panel
/// kernels otherwise.
#[inline]
pub fn use_int8_activations_for(layer_a8: bool, m: usize) -> bool {
    if !layer_a8 && act_quant_mode() != ActQuantMode::Int8 {
        return false;
    }
    match act_quant_mode() {
        ActQuantMode::Fp32 => false,
        ActQuantMode::Int8 => true,
        ActQuantMode::Auto => layer_a8 && m <= auto_int8_max_m(),
    }
}

/// Default activation-scale granularity. Per-token matches the historical A8
/// path; `BITTY_ACT_QUANT_GROUP=1` switches to per-group absmax.
pub fn default_act_granularity() -> ActQuantGranularity {
    static G: OnceLock<ActQuantGranularity> = OnceLock::new();
    *G.get_or_init(|| match std::env::var("BITTY_ACT_QUANT_GROUP") {
        Ok(v) if matches!(v.trim(), "1" | "true" | "yes" | "group" | "per-group") => {
            ActQuantGranularity::PerGroup
        }
        _ => ActQuantGranularity::PerToken,
    })
}

/// Absmax of `|x|` over `row`, SIMD-accelerated when a backend is available.
#[inline]
pub fn absmax(row: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512_enabled() && crate::simd::cpu_has_avx512() {
            return unsafe { absmax_avx512(row) };
        }
        if crate::simd::cpu_has_avx2_fma()
            && (crate::simd::avx2_enabled() || crate::simd::avx512_enabled())
        {
            return unsafe { absmax_avx2(row) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::simd::neon_enabled() {
            return unsafe { absmax_neon(row) };
        }
    }
    absmax_scalar(row)
}

fn absmax_scalar(row: &[f32]) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in row {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    max_abs
}

/// Symmetric INT8 scale pair: `(act_scale, inv_scale)` with
/// `act_scale = max(|x|) / 127`, or `(1, 1)` when the slice is all zeros.
#[inline]
pub fn symmetric_i8_scales(max_abs: f32) -> (f32, f32) {
    if max_abs == 0.0 || !max_abs.is_finite() {
        (1.0, 1.0)
    } else {
        let act_scale = max_abs / 127.0;
        (act_scale, 1.0 / act_scale)
    }
}

/// Round half away from zero, matching `f32::round`.
#[inline]
fn round_away(x: f32) -> f32 {
    x.round()
}

/// Quantize one f32 value with a precomputed inverse scale.
#[inline]
pub fn quantize_f32_to_i8(v: f32, inv_scale: f32) -> i8 {
    round_away(v * inv_scale).clamp(-127.0, 127.0) as i8
}

/// Quantize `m` activation rows of length `k` to INT8.
///
/// `weight_group_size` is the packed-weight group size used to precompute
/// per-group activation sums (`0` → a single group covering `k`).
pub fn quantize_activations(
    input: &[f32],
    m: usize,
    k: usize,
    weight_group_size: usize,
    granularity: ActQuantGranularity,
) -> QuantizedActs {
    let gs = weight_group_size;
    let num_groups = if gs == 0 { 1 } else { k.div_ceil(gs) };
    let scale_groups = match granularity {
        ActQuantGranularity::PerToken => 1,
        ActQuantGranularity::PerGroup => num_groups,
    };
    let mut q = vec![0i8; m * k];
    let mut scales = vec![0.0f32; m * scale_groups];
    let mut inv_scales = vec![0.0f32; m * scale_groups];
    let mut group_sums = vec![0i32; m * num_groups];

    for i in 0..m {
        let row = &input[i * k..i * k + k];
        let q_row = &mut q[i * k..i * k + k];
        match granularity {
            ActQuantGranularity::PerToken => {
                let (s, inv) = symmetric_i8_scales(absmax(row));
                scales[i] = s;
                inv_scales[i] = inv;
                quantize_row(row, q_row, inv);
            }
            ActQuantGranularity::PerGroup => {
                for g in 0..num_groups {
                    let t0 = if gs == 0 { 0 } else { g * gs };
                    let t1 = if gs == 0 { k } else { ((g + 1) * gs).min(k) };
                    let (s, inv) = symmetric_i8_scales(absmax(&row[t0..t1]));
                    scales[i * num_groups + g] = s;
                    inv_scales[i * num_groups + g] = inv;
                    quantize_row(&row[t0..t1], &mut q_row[t0..t1], inv);
                }
            }
        }
        for g in 0..num_groups {
            let t0 = if gs == 0 { 0 } else { g * gs };
            let t1 = if gs == 0 { k } else { ((g + 1) * gs).min(k) };
            group_sums[i * num_groups + g] = sum_i8(&q_row[t0..t1]);
        }
    }

    QuantizedActs {
        q,
        scales,
        inv_scales,
        group_sums,
        weight_group_size: gs,
        num_groups,
        granularity,
        m,
        k,
    }
}

/// Quantize a single row in place.
pub fn quantize_row(row: &[f32], out: &mut [i8], inv_scale: f32) {
    debug_assert_eq!(row.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512_enabled() && crate::simd::cpu_has_avx512() {
            unsafe { quantize_row_avx512(row, out, inv_scale) };
            return;
        }
        if crate::simd::cpu_has_avx2_fma()
            && (crate::simd::avx2_enabled() || crate::simd::avx512_enabled())
        {
            unsafe { quantize_row_avx2(row, out, inv_scale) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::simd::neon_enabled() {
            unsafe { quantize_row_neon(row, out, inv_scale) };
            return;
        }
    }
    quantize_row_scalar(row, out, inv_scale);
}

fn quantize_row_scalar(row: &[f32], out: &mut [i8], inv_scale: f32) {
    for (dst, &v) in out.iter_mut().zip(row) {
        *dst = quantize_f32_to_i8(v, inv_scale);
    }
}

/// Horizontal sum of `i8` values.
pub fn sum_i8(row: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512_enabled() && crate::simd::cpu_has_avx512() {
            return unsafe { sum_i8_avx512(row) };
        }
        if crate::simd::cpu_has_avx2_fma()
            && (crate::simd::avx2_enabled() || crate::simd::avx512_enabled())
        {
            return unsafe { sum_i8_avx2(row) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::simd::neon_enabled() {
            return unsafe { sum_i8_neon(row) };
        }
    }
    row.iter().map(|&v| v as i32).sum()
}

// ---------------------------------------------------------------------------
// x86 SIMD
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn absmax_avx512(row: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let ptr = row.as_ptr();
    let mut vmax = _mm512_setzero_ps();
    let sign = _mm512_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(ptr.add(i));
        let a = _mm512_andnot_ps(sign, v);
        vmax = _mm512_max_ps(vmax, a);
        i += 16;
    }
    let mut max_abs = _mm512_reduce_max_ps(vmax);
    while i < n {
        let a = (*ptr.add(i)).abs();
        if a > max_abs {
            max_abs = a;
        }
        i += 1;
    }
    max_abs
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn absmax_avx2(row: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let ptr = row.as_ptr();
    let mut vmax = _mm256_setzero_ps();
    let sign = _mm256_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(ptr.add(i));
        let a = _mm256_andnot_ps(sign, v);
        vmax = _mm256_max_ps(vmax, a);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(vmax, 1);
    let lo = _mm256_castps256_ps128(vmax);
    let m = _mm_max_ps(lo, hi);
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    let mut max_abs = _mm_cvtss_f32(m);
    while i < n {
        let a = (*ptr.add(i)).abs();
        if a > max_abs {
            max_abs = a;
        }
        i += 1;
    }
    max_abs
}

/// Round-half-away-from-zero for a SIMD f32 vector, matching `f32::round`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn round_away_avx512(v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let sign = _mm512_set1_ps(-0.0);
    let half = _mm512_set1_ps(0.5);
    let signed_half = _mm512_or_ps(_mm512_and_ps(v, sign), half);
    _mm512_roundscale_ps(
        _mm512_add_ps(v, signed_half),
        _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn round_away_avx(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_ps(-0.0);
    let half = _mm256_set1_ps(0.5);
    let signed_half = _mm256_or_ps(_mm256_and_ps(v, sign), half);
    _mm256_round_ps(
        _mm256_add_ps(v, signed_half),
        _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_row_avx512(row: &[f32], out: &mut [i8], inv_scale: f32) {
    use std::arch::x86_64::*;
    let n = row.len();
    let src = row.as_ptr();
    let dst = out.as_mut_ptr();
    let inv = _mm512_set1_ps(inv_scale);
    let lo = _mm512_set1_ps(-127.0);
    let hi = _mm512_set1_ps(127.0);
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_mul_ps(_mm512_loadu_ps(src.add(i)), inv);
        let r = round_away_avx512(v);
        let c = _mm512_min_ps(_mm512_max_ps(r, lo), hi);
        let i32s = _mm512_cvtps_epi32(c);
        let packed = _mm512_cvtepi32_epi8(i32s);
        _mm_storeu_si128(dst.add(i) as *mut __m128i, packed);
        i += 16;
    }
    while i < n {
        *dst.add(i) = quantize_f32_to_i8(*src.add(i), inv_scale);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_avx2(row: &[f32], out: &mut [i8], inv_scale: f32) {
    use std::arch::x86_64::*;
    let n = row.len();
    let src = row.as_ptr();
    let dst = out.as_mut_ptr();
    let inv = _mm256_set1_ps(inv_scale);
    let lo = _mm256_set1_ps(-127.0);
    let hi = _mm256_set1_ps(127.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_mul_ps(_mm256_loadu_ps(src.add(i)), inv);
        let r = round_away_avx(v);
        let c = _mm256_min_ps(_mm256_max_ps(r, lo), hi);
        let i32s = _mm256_cvtps_epi32(c);
        // Pack 8 i32 → 8 i8 via two-step packs.
        let i16s = _mm_packs_epi32(
            _mm256_castsi256_si128(i32s),
            _mm256_extracti128_si256(i32s, 1),
        );
        let i8s = _mm_packs_epi16(i16s, i16s);
        _mm_storel_epi64(dst.add(i) as *mut __m128i, i8s);
        i += 8;
    }
    while i < n {
        *dst.add(i) = quantize_f32_to_i8(*src.add(i), inv_scale);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn sum_i8_avx512(row: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let ptr = row.as_ptr();
    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= n {
        let v = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
        let lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v));
        let hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v, 1));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(lo, _mm512_set1_epi16(1)));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(hi, _mm512_set1_epi16(1)));
        i += 64;
    }
    let mut sum = _mm512_reduce_add_epi32(acc);
    while i < n {
        sum += *ptr.add(i) as i32;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_i8_avx2(row: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let ptr = row.as_ptr();
    let mut acc = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm_loadu_si128(ptr.add(i) as *const __m128i);
        let w = _mm256_cvtepi8_epi16(v);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w, ones));
        i += 16;
    }
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    let mut sum = _mm_cvtsi128_si32(s);
    while i < n {
        sum += *ptr.add(i) as i32;
        i += 1;
    }
    sum
}

// ---------------------------------------------------------------------------
// NEON SIMD
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn absmax_neon(row: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = row.len();
    let ptr = row.as_ptr();
    let mut vmax = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let v = vld1q_f32(ptr.add(i));
        vmax = vmaxq_f32(vmax, vabsq_f32(v));
        i += 4;
    }
    let mut max_abs = vmaxvq_f32(vmax);
    while i < n {
        let a = (*ptr.add(i)).abs();
        if a > max_abs {
            max_abs = a;
        }
        i += 1;
    }
    max_abs
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_neon(row: &[f32], out: &mut [i8], inv_scale: f32) {
    use std::arch::aarch64::*;
    let n = row.len();
    let src = row.as_ptr();
    let dst = out.as_mut_ptr();
    let inv = vdupq_n_f32(inv_scale);
    let lo = vdupq_n_f32(-127.0);
    let hi = vdupq_n_f32(127.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let v0 = vminq_f32(
            vmaxq_f32(vrndaq_f32(vmulq_f32(vld1q_f32(src.add(i)), inv)), lo),
            hi,
        );
        let v1 = vminq_f32(
            vmaxq_f32(vrndaq_f32(vmulq_f32(vld1q_f32(src.add(i + 4)), inv)), lo),
            hi,
        );
        let i0 = vcvtnq_s32_f32(v0);
        let i1 = vcvtnq_s32_f32(v1);
        let i16s = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        let i8s = vqmovn_s16(i16s);
        vst1_s8(dst.add(i), i8s);
        i += 8;
    }
    while i < n {
        *dst.add(i) = quantize_f32_to_i8(*src.add(i), inv_scale);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_i8_neon(row: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let n = row.len();
    let ptr = row.as_ptr();
    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= n {
        let v = vld1q_s8(ptr.add(i));
        acc = vaddq_s32(acc, vpaddlq_s16(vpaddlq_s8(v)));
        i += 16;
    }
    let mut sum = vaddvq_s32(acc);
    while i < n {
        sum += *ptr.add(i) as i32;
        i += 1;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patterned(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed) % 10000) as f32;
                (x / 10000.0 - 0.5) * 3.0
            })
            .collect()
    }

    #[test]
    fn zero_row_is_zero_safe() {
        let q = quantize_activations(&[0.0; 8], 1, 8, 4, ActQuantGranularity::PerToken);
        assert_eq!(q.scales[0], 1.0);
        assert!(q.q.iter().all(|&v| v == 0));
        assert_eq!(q.group_sums, vec![0, 0]);
    }

    #[test]
    fn simd_quant_matches_scalar() {
        let row = patterned(67, 9);
        let (s, inv) = symmetric_i8_scales(absmax_scalar(&row));
        let _ = s;
        let mut scalar = vec![0i8; row.len()];
        quantize_row_scalar(&row, &mut scalar, inv);
        let mut simd = vec![0i8; row.len()];
        quantize_row(&row, &mut simd, inv);
        assert_eq!(scalar, simd);
        assert_eq!(
            sum_i8(&scalar),
            scalar.iter().map(|&v| v as i32).sum::<i32>()
        );
        let abs_s = absmax_scalar(&row);
        let abs_v = absmax(&row);
        assert!((abs_s - abs_v).abs() <= 1e-6 * abs_s.max(1.0));
    }

    #[test]
    fn per_group_scales_and_sums() {
        let input = patterned(16, 3);
        let q = quantize_activations(&input, 1, 16, 8, ActQuantGranularity::PerGroup);
        assert_eq!(q.scales.len(), 2);
        assert_eq!(q.group_sums.len(), 2);
        let s0: i32 = q.q[..8].iter().map(|&v| v as i32).sum();
        let s1: i32 = q.q[8..].iter().map(|&v| v as i32).sum();
        assert_eq!(q.group_sums[0], s0);
        assert_eq!(q.group_sums[1], s1);
        for &v in &q.q {
            assert!((-127..=127).contains(&v));
        }
    }

    #[test]
    fn clamp_to_127() {
        let mut row = vec![0.0f32; 4];
        row[0] = 10.0;
        row[1] = -10.0;
        row[2] = 5.0;
        let q = quantize_activations(&row, 1, 4, 0, ActQuantGranularity::PerToken);
        assert_eq!(q.q[0], 127);
        assert_eq!(q.q[1], -127);
    }

    #[test]
    fn hybrid_auto_dispatches_decode_to_int8_and_prefill_to_fp32() {
        with_act_quant_mode(ActQuantMode::Auto, || {
            assert!(use_int8_activations_for(true, 1));
            assert!(!use_int8_activations_for(true, 2));
            assert!(!use_int8_activations_for(true, 16));
            assert!(!use_int8_activations_for(false, 1));
        });
        with_act_quant_mode(ActQuantMode::Int8, || {
            assert!(use_int8_activations_for(true, 1));
            assert!(use_int8_activations_for(true, 16));
            assert!(use_int8_activations_for(false, 4));
        });
        with_act_quant_mode(ActQuantMode::Fp32, || {
            assert!(!use_int8_activations_for(true, 1));
            assert!(!use_int8_activations_for(true, 16));
        });
        assert_eq!(ActQuantMode::parse("hybrid").unwrap(), ActQuantMode::Auto);
        assert_eq!(ActQuantMode::parse("fp32").unwrap(), ActQuantMode::Fp32);
        assert_eq!(ActQuantMode::parse("int8").unwrap(), ActQuantMode::Int8);
    }
}
