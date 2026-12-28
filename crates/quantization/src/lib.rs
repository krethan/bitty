pub mod act_quant;
pub mod lut;
pub mod q4;
pub mod qmatmul;
pub mod scheme;
pub mod simd;
pub mod storage;
pub mod ternary;

pub use act_quant::{
    act_quant_mode, act_quant_name, auto_int8_max_m, quantize_activations, set_act_quant_mode,
    use_int8_activations, use_int8_activations_for, with_act_quant_mode, ActQuantGranularity,
    ActQuantMode, QuantizedActs, AUTO_INT8_MAX_M,
};
pub use lut::{
    lut_kernel_enabled, prepack_ternary_tensor, set_ternary_kernel_mode, ternary_kernel_mode,
    with_ternary_kernel_mode, LutLayout, LutPrepacked, TernaryKernelMode,
};
pub use q4::{q4_dequantize, q4_encode, quantize_q4_grouped, quantize_q4_grouped_with_threshold};
pub use qmatmul::{
    fused_binary_matmul, fused_q4_int8_matmul, fused_q4_int8_matmul_multi, fused_q4_matmul,
    fused_q4_matmul_multi, fused_ternary_int8_matmul, fused_ternary_int8_matmul_multi,
    fused_ternary_matmul, fused_ternary_matmul_direct, fused_ternary_matmul_gather,
    fused_ternary_matmul_multi, quantize_binary,
};
pub use scheme::{OutlierMap, QuantConfig, QuantScheme, QuantizedTensor, ScaleMode};
pub use simd::{available_simd_backends, simd_backend, simd_backend_name, SimdBackend};
pub use storage::{ByteStorage, F32Storage, I8Storage, MappedRegion, U16Storage};
pub use ternary::{
    binary_dequantize, binary_quantize, binary_quantize_per_neuron, quantize_grouped_with_outliers,
    quantize_grouped_with_outliers_and_threshold,
    quantize_grouped_with_outliers_threshold_and_scale, quantize_per_neuron_with_threshold,
    quantize_per_neuron_with_threshold_and_scale, quantize_ternary_with_config,
    quantize_with_outliers, quantize_with_outliers_and_threshold, ternary_dequantize,
    ternary_quantize,
};
