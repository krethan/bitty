use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DType {
    F32,
    Ternary,
}

impl DType {
    pub fn size_in_bytes(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::Ternary => 1,
        }
    }

    pub fn bit_width(&self) -> usize {
        match self {
            DType::F32 => 32,
            DType::Ternary => 2,
        }
    }

    pub fn elems_per_byte(&self) -> usize {
        match self {
            DType::Ternary => 4,
            _ => 1,
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, DType::Ternary)
    }

    pub fn is_float(&self) -> bool {
        matches!(self, DType::F32)
    }

    pub fn name(&self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::Ternary => "ternary",
        }
    }
}
