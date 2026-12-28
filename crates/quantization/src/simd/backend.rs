//! Runtime SIMD backend selection for quantized kernels.
//!
//! Dispatch on `x86_64` is `AVX-512 VNNI → AVX-512BW → AVX2 → scalar` for
//! INT8 dots, and `AVX-512 → AVX2+FMA → scalar` for the f32 kernels. On
//! `aarch64` it is `NEON dotprod → NEON → scalar`. Default binaries stay
//! portable: AVX-512 / AVX2 / NEON kernels are compiled with
//! `#[target_feature]` and only entered after runtime detection.
//!
//! Environment:
//! - `BITTY_FORCE_SCALAR=1` forces the scalar path (takes precedence).
//! - `BITTY_SIMD_BACKEND=auto|scalar|avx2|avx512|avx512vnni|avx512bw|neon|neon-dotprod`
//!   requests a backend. `auto` (default) picks the best available backend.
//!   An unsupported or unknown override falls back to `auto` and logs a
//!   warning once.

use std::cell::Cell;
use std::sync::OnceLock;

/// Active SIMD backend for quantized decode, prefill, attention, and `lm_head`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdBackend {
    Scalar,
    Avx2,
    Avx512,
    Neon,
}

impl SimdBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => None,
            "scalar" => Some(Self::Scalar),
            "avx2" => Some(Self::Avx2),
            "avx512" | "avx-512" | "avx512vnni" | "avx512-vnni" | "avx512bw" | "avx512-bw" => {
                Some(Self::Avx512)
            }
            "neon" | "neon-dotprod" | "dotprod" => Some(Self::Neon),
            _ => None,
        }
    }
}

thread_local! {
    static FORCE_SCALAR: Cell<bool> = const { Cell::new(false) };
    static BACKEND_OVERRIDE: Cell<Option<SimdBackend>> = const { Cell::new(None) };
    /// When set, INT8 x86 kernels skip VNNI and use the BW/AVX2 maddubs path.
    static FORCE_INT8_NOVNNI: Cell<bool> = const { Cell::new(false) };
    /// When set, INT8 NEON kernels skip `sdot` and use the baseline mull path.
    static FORCE_INT8_NODOTPROD: Cell<bool> = const { Cell::new(false) };
}

/// Force the scalar kernels on this thread. Used by parity tests.
pub fn set_force_scalar(force: bool) {
    FORCE_SCALAR.with(|c| c.set(force));
}

/// Override the SIMD backend on this thread. `None` restores env/CPU selection.
pub fn set_backend_override(backend: Option<SimdBackend>) {
    BACKEND_OVERRIDE.with(|c| c.set(backend));
}

/// Run `f` with scalar kernels on this thread, then restore the previous flag.
pub fn with_scalar_kernels<R>(f: impl FnOnce() -> R) -> R {
    let prev = FORCE_SCALAR.with(|c| c.get());
    set_force_scalar(true);
    let out = f();
    set_force_scalar(prev);
    out
}

/// Run `f` with `backend` selected on this thread, then restore the override.
pub fn with_simd_backend<R>(backend: SimdBackend, f: impl FnOnce() -> R) -> R {
    let prev_force = FORCE_SCALAR.with(|c| c.get());
    let prev_override = BACKEND_OVERRIDE.with(|c| c.get());
    set_force_scalar(backend == SimdBackend::Scalar);
    set_backend_override(if backend == SimdBackend::Scalar {
        None
    } else {
        Some(backend)
    });
    let out = f();
    set_force_scalar(prev_force);
    set_backend_override(prev_override);
    out
}

/// True when this CPU can run the AVX2+FMA kernels.
#[inline]
pub fn cpu_has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// True when this CPU can run the AVX-512 kernels (`avx512f` + `bw` + `vl`).
#[inline]
pub fn cpu_has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// True when this CPU can run AVX-512 VNNI INT8 dots.
/// True when this CPU can run AVX-512 VBMI (`vpermb`) + VNNI (`vpdpbusd`) LUT dots.
#[inline]
pub fn cpu_has_avx512vbmi() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        cpu_has_avx512vnni() && is_x86_feature_detected!("avx512vbmi")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// True when AVX-512 LUT kernels should use VBMI+VNNI (`vpermb` + `vpdpbusd`).
#[inline]
pub fn avx512_lut_use_vbmi_vnni() -> bool {
    avx512_int8_use_vnni() && cpu_has_avx512vbmi()
}

pub fn cpu_has_avx512vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        cpu_has_avx512()
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// True when this CPU can run NEON `sdot` INT8 dots.
#[inline]
pub fn cpu_has_neon_dotprod() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// True when this target can run the NEON kernels (always on `aarch64`).
#[inline]
pub fn cpu_has_neon() -> bool {
    cfg!(target_arch = "aarch64")
}

fn force_scalar_env() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("BITTY_FORCE_SCALAR").is_some())
}

fn requested_backend_raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| {
        let raw = std::env::var("BITTY_SIMD_BACKEND").ok()?;
        let trimmed = raw.trim().to_ascii_lowercase();
        if trimmed.is_empty() || trimmed == "auto" {
            None
        } else {
            Some(trimmed)
        }
    })
    .clone()
}

fn requested_backend_env() -> Option<SimdBackend> {
    static REQ: OnceLock<Option<SimdBackend>> = OnceLock::new();
    *REQ.get_or_init(|| {
        let trimmed = requested_backend_raw()?;
        match SimdBackend::parse(&trimmed) {
            Some(b) => Some(b),
            None => {
                log::warn!(
                    "unknown BITTY_SIMD_BACKEND={trimmed:?}; falling back to auto \
                     (expected auto|scalar|avx2|avx512|avx512vnni|avx512bw|neon|neon-dotprod)"
                );
                None
            }
        }
    })
}

fn env_forces_int8_novnni() -> bool {
    matches!(
        requested_backend_raw().as_deref(),
        Some("avx512bw" | "avx512-bw")
    )
}

fn env_forces_int8_nodotprod() -> bool {
    matches!(requested_backend_raw().as_deref(), Some("neon"))
}

fn env_requires_vnni() -> bool {
    matches!(
        requested_backend_raw().as_deref(),
        Some("avx512vnni" | "avx512-vnni")
    )
}

fn env_requires_dotprod() -> bool {
    matches!(
        requested_backend_raw().as_deref(),
        Some("neon-dotprod" | "dotprod")
    )
}

fn backend_available(backend: SimdBackend) -> bool {
    match backend {
        SimdBackend::Scalar => true,
        SimdBackend::Avx2 => cpu_has_avx2_fma(),
        SimdBackend::Avx512 => cpu_has_avx512(),
        SimdBackend::Neon => cpu_has_neon(),
    }
}

/// Best backend for this CPU, ignoring env overrides.
pub fn auto_simd_backend() -> SimdBackend {
    if cpu_has_avx512() {
        SimdBackend::Avx512
    } else if cpu_has_avx2_fma() {
        SimdBackend::Avx2
    } else if cpu_has_neon() {
        SimdBackend::Neon
    } else {
        SimdBackend::Scalar
    }
}

fn resolve_requested(requested: SimdBackend) -> SimdBackend {
    if backend_available(requested) {
        return requested;
    }
    static WARNED: OnceLock<()> = OnceLock::new();
    WARNED.get_or_init(|| {
        log::warn!(
            "BITTY_SIMD_BACKEND={} is not supported on this CPU; falling back to {}",
            requested.as_str(),
            auto_simd_backend().as_str()
        );
    });
    auto_simd_backend()
}

/// Selected SIMD backend for this thread.
///
/// `BITTY_FORCE_SCALAR=1` always wins. Otherwise a thread-local override
/// (tests / benches) is honored when the CPU supports it, then
/// `BITTY_SIMD_BACKEND`, then `auto`.
#[inline]
pub fn simd_backend() -> SimdBackend {
    if FORCE_SCALAR.with(|c| c.get()) || force_scalar_env() {
        return SimdBackend::Scalar;
    }
    if let Some(over) = BACKEND_OVERRIDE.with(|c| c.get()) {
        if over == SimdBackend::Scalar || backend_available(over) {
            return over;
        }
        return auto_simd_backend();
    }
    match requested_backend_env() {
        Some(req) => resolve_requested(req),
        None => auto_simd_backend(),
    }
}

/// Name of the active SIMD backend.
///
/// INT8-capable CPUs report the integer ISA actually used:
/// `avx512vnni`, `avx512bw`, `avx2`, `neon-dotprod`, `neon`, or `scalar`.
#[inline]
pub fn simd_backend_name() -> &'static str {
    match simd_backend() {
        SimdBackend::Avx512 if avx512_int8_use_vnni() => "avx512vnni",
        SimdBackend::Avx512 => "avx512bw",
        SimdBackend::Neon if neon_int8_use_dotprod() => "neon-dotprod",
        other => other.as_str(),
    }
}

/// True when AVX-512 INT8 kernels should emit `vpdpbusd`.
#[inline]
pub fn avx512_int8_use_vnni() -> bool {
    if !avx512_enabled() || !cpu_has_avx512vnni() {
        return false;
    }
    if FORCE_INT8_NOVNNI.with(|c| c.get()) || env_forces_int8_novnni() {
        return false;
    }
    true
}

#[allow(dead_code)]
fn _env_int8_requests() {
    let _ = env_requires_vnni();
    let _ = env_requires_dotprod();
}

/// True when NEON INT8 kernels should emit `sdot`.
#[inline]
pub fn neon_int8_use_dotprod() -> bool {
    if !neon_enabled() || !cpu_has_neon_dotprod() {
        return false;
    }
    if FORCE_INT8_NODOTPROD.with(|c| c.get()) || env_forces_int8_nodotprod() {
        return false;
    }
    true
}

/// Force the AVX-512BW (non-VNNI) INT8 path on this thread.
pub fn set_force_int8_novnni(force: bool) {
    FORCE_INT8_NOVNNI.with(|c| c.set(force));
}

/// Force the baseline NEON (non-dotprod) INT8 path on this thread.
pub fn set_force_int8_nodotprod(force: bool) {
    FORCE_INT8_NODOTPROD.with(|c| c.set(force));
}

/// True when a non-scalar quantized SIMD backend is active.
#[inline]
pub fn simd_kernels_enabled() -> bool {
    simd_backend() != SimdBackend::Scalar
}

/// True when the AVX2 kernels should run for this call.
#[inline]
pub fn avx2_enabled() -> bool {
    simd_backend() == SimdBackend::Avx2
}

/// True when the AVX-512 kernels should run for this call.
#[inline]
pub fn avx512_enabled() -> bool {
    simd_backend() == SimdBackend::Avx512
}

/// True when the NEON kernels should run for this call.
#[inline]
pub fn neon_enabled() -> bool {
    simd_backend() == SimdBackend::Neon
}

/// Column alignment used by SIMD decode chunks so Rayon splits stay on the
/// same 64/32/16/scalar cascade as the single-thread kernel.
#[inline]
pub fn simd_col_align() -> usize {
    match simd_backend() {
        SimdBackend::Avx512 => 64,
        SimdBackend::Avx2 => 32,
        SimdBackend::Neon => 16,
        SimdBackend::Scalar => 32,
    }
}

/// Backends this CPU can execute, including scalar.
pub fn available_simd_backends() -> Vec<SimdBackend> {
    let mut out = vec![SimdBackend::Scalar];
    if cpu_has_avx2_fma() {
        out.push(SimdBackend::Avx2);
    }
    if cpu_has_avx512() {
        out.push(SimdBackend::Avx512);
    }
    if cpu_has_neon() {
        out.push(SimdBackend::Neon);
    }
    out
}
