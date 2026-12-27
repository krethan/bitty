//! Runtime SIMD backend selection for quantized kernels.
//!
//! Dispatch on `x86_64` is `AVX-512 → AVX2+FMA → scalar`. On `aarch64` it is
//! `NEON → scalar`. Default binaries stay portable: AVX-512 / AVX2 kernels
//! are compiled with `#[target_feature]` and only entered after runtime
//! detection.
//!
//! Environment:
//! - `BITTY_FORCE_SCALAR=1` forces the scalar path (takes precedence).
//! - `BITTY_SIMD_BACKEND=auto|scalar|avx2|avx512|neon` requests a backend.
//!   `auto` (default) picks the best available backend. An unsupported or
//!   unknown override falls back to `auto` and logs a warning once.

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
            "avx512" | "avx-512" => Some(Self::Avx512),
            "neon" => Some(Self::Neon),
            _ => None,
        }
    }
}

thread_local! {
    static FORCE_SCALAR: Cell<bool> = const { Cell::new(false) };
    static BACKEND_OVERRIDE: Cell<Option<SimdBackend>> = const { Cell::new(None) };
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

/// True when this target can run the NEON kernels (always on `aarch64`).
#[inline]
pub fn cpu_has_neon() -> bool {
    cfg!(target_arch = "aarch64")
}

fn force_scalar_env() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("BITTY_FORCE_SCALAR").is_some())
}

fn requested_backend_env() -> Option<SimdBackend> {
    static REQ: OnceLock<Option<SimdBackend>> = OnceLock::new();
    *REQ.get_or_init(|| {
        let raw = std::env::var("BITTY_SIMD_BACKEND").ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return None;
        }
        match SimdBackend::parse(trimmed) {
            Some(b) => Some(b),
            None => {
                log::warn!(
                    "unknown BITTY_SIMD_BACKEND={trimmed:?}; falling back to auto \
                     (expected auto|scalar|avx2|avx512|neon)"
                );
                None
            }
        }
    })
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

/// Name of the active SIMD backend (`scalar`, `avx2`, `avx512`, or `neon`).
#[inline]
pub fn simd_backend_name() -> &'static str {
    simd_backend().as_str()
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
