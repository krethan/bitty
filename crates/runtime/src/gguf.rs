use crate::config::ModelConfig;
use bitllm_tensor::Tensor;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;

const GGUF_MAGIC: u32 = 0x46554747;
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    /// Microsoft `bitnet.cpp` I2_S. Type id 36 is unused in current upstream
    /// llama.cpp; accepted so official BitNet GGUFs can load.
    I2S = 36,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            30 => Some(Self::BF16),
            34 => Some(Self::TQ1_0),
            35 => Some(Self::TQ2_0),
            36 => Some(Self::I2S),
            _ => None,
        }
    }

    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 => 32,
            Self::Q8_0 | Self::Q8_1 | Self::I8 => 32,
            Self::Q2K => 32,
            Self::Q3K => 32,
            Self::Q4K => 32,
            Self::Q5K => 32,
            Self::Q6K => 32,
            Self::Q8K => 32,
            Self::I32 => 4,
            Self::TQ1_0 | Self::TQ2_0 => 256,
            Self::I2S => 128,
        }
    }

    pub fn is_native_ternary(&self) -> bool {
        matches!(self, Self::TQ1_0 | Self::TQ2_0 | Self::I2S)
    }

    pub fn ternary_kind(&self) -> Option<crate::gguf_ternary::GgmlTernaryKind> {
        match self {
            Self::TQ1_0 => Some(crate::gguf_ternary::GgmlTernaryKind::Tq1),
            Self::TQ2_0 => Some(crate::gguf_ternary::GgmlTernaryKind::Tq2),
            Self::I2S => Some(crate::gguf_ternary::GgmlTernaryKind::I2s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl MetadataValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint8(v) => Some(*v as u64),
            Self::Int8(v) => Some(*v as u64),
            Self::Uint16(v) => Some(*v as u64),
            Self::Int16(v) => Some(*v as u64),
            Self::Uint32(v) => Some(*v as u64),
            Self::Int32(v) => Some(*v as u64),
            Self::Uint64(v) => Some(*v),
            Self::Int64(v) => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float32(v) => Some(*v),
            Self::Float64(v) => Some(*v as f32),
            Self::Uint32(v) => Some(*v as f32),
            Self::Int32(v) => Some(*v as f32),
            Self::Uint64(v) => Some(*v as f32),
            Self::Int64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub n_dimensions: u32,
    pub dimensions: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

#[derive(Debug)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensor_infos: Vec<GgufTensorInfo>,
    pub alignment: u64,
}

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    InvalidMetadataType(u32),
    InvalidGgmlType(u32),
    MissingField(String),
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "IO error: {}", e),
            Self::InvalidMagic => write!(f, "Invalid GGUF magic number"),
            Self::UnsupportedVersion(v) => write!(f, "Unsupported GGUF version: {}", v),
            Self::InvalidMetadataType(t) => write!(f, "Invalid metadata value type: {}", t),
            Self::InvalidGgmlType(t) => write!(f, "Invalid GGML type: {}", t),
            Self::MissingField(k) => write!(f, "Missing required field: {}", k),
        }
    }
}

impl std::error::Error for GgufError {}
impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self) -> io::Result<u8> {
        if self.pos >= self.data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "overrun"));
        }
        let v = self.data[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_i8(&mut self) -> io::Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> io::Result<u16> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn read_i16(&mut self) -> io::Result<i16> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(i16::from_le_bytes(buf))
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_i32(&mut self) -> io::Result<i32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    fn read_u64(&mut self) -> io::Result<u64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_i64(&mut self) -> io::Result<i64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(i64::from_le_bytes(buf))
    }

    fn read_f32(&mut self) -> io::Result<f32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(f32::from_le_bytes(buf))
    }

    fn read_f64(&mut self) -> io::Result<f64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(f64::from_le_bytes(buf))
    }

    fn read_bytes(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "overrun"));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        if self.pos + buf.len() > self.data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "overrun"));
        }
        buf.copy_from_slice(&self.data[self.pos..self.pos + buf.len()]);
        self.pos += buf.len();
        Ok(())
    }

    fn read_gguf_string(&mut self) -> io::Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    fn pos(&self) -> usize {
        self.pos
    }
}

fn read_metadata_value(cursor: &mut Cursor, type_id: u32) -> Result<MetadataValue, GgufError> {
    match type_id {
        0 => Ok(MetadataValue::Uint8(cursor.read_u8()?)),
        1 => Ok(MetadataValue::Int8(cursor.read_i8()?)),
        2 => Ok(MetadataValue::Uint16(cursor.read_u16()?)),
        3 => Ok(MetadataValue::Int16(cursor.read_i16()?)),
        4 => Ok(MetadataValue::Uint32(cursor.read_u32()?)),
        5 => Ok(MetadataValue::Int32(cursor.read_i32()?)),
        6 => Ok(MetadataValue::Float32(cursor.read_f32()?)),
        7 => Ok(MetadataValue::Bool(cursor.read_u8()? != 0)),
        8 => Ok(MetadataValue::String(cursor.read_gguf_string()?)),
        9 => {
            let elem_type = cursor.read_u32()?;
            let len = cursor.read_u64()? as usize;
            let mut arr = Vec::with_capacity(len);
            for _ in 0..len {
                arr.push(read_metadata_value(cursor, elem_type)?);
            }
            Ok(MetadataValue::Array(arr))
        }
        10 => Ok(MetadataValue::Uint64(cursor.read_u64()?)),
        11 => Ok(MetadataValue::Int64(cursor.read_i64()?)),
        12 => Ok(MetadataValue::Float64(cursor.read_f64()?)),
        _ => Err(GgufError::InvalidMetadataType(type_id)),
    }
}

fn read_header(cursor: &mut Cursor) -> Result<GgufHeader, GgufError> {
    let magic = cursor.read_u32()?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic);
    }

    let version = cursor.read_u32()?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let tensor_count = cursor.read_u64()?;
    let metadata_kv_count = cursor.read_u64()?;

    let mut metadata = HashMap::new();
    for _ in 0..metadata_kv_count {
        let key = cursor.read_gguf_string()?;
        let value_type = cursor.read_u32()?;
        let value = read_metadata_value(cursor, value_type)?;
        metadata.insert(key, value);
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

    let mut tensor_infos = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = cursor.read_gguf_string()?;
        let n_dimensions = cursor.read_u32()?;
        let mut dimensions = Vec::with_capacity(n_dimensions as usize);
        for _ in 0..n_dimensions {
            dimensions.push(cursor.read_u64()?);
        }
        let ggml_type_id = cursor.read_u32()?;
        let ggml_type =
            GgmlType::from_u32(ggml_type_id).ok_or(GgufError::InvalidGgmlType(ggml_type_id))?;
        let offset = cursor.read_u64()?;

        tensor_infos.push(GgufTensorInfo {
            name,
            n_dimensions,
            dimensions,
            ggml_type,
            offset,
        });
    }

    Ok(GgufHeader {
        version,
        tensor_count,
        metadata,
        tensor_infos,
        alignment,
    })
}

fn align_offset(offset: u64, alignment: u64) -> u64 {
    (offset + alignment - 1) & !(alignment - 1)
}

#[derive(Debug)]
pub struct GgufLoader {
    header: GgufHeader,
    mmap: Mmap,
    data_offset: u64,
}

impl GgufLoader {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let file = File::open(path.as_ref())?;
        let mmap = unsafe { Mmap::map(&file)? };

        let mut cursor = Cursor::new(&mmap);
        let header = read_header(&mut cursor)?;

        let data_offset = align_offset(cursor.pos() as u64, header.alignment);

        Ok(Self {
            header,
            mmap,
            data_offset,
        })
    }

    pub fn header(&self) -> &GgufHeader {
        &self.header
    }

    pub fn metadata(&self) -> &HashMap<String, MetadataValue> {
        &self.header.metadata
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.header.metadata.get(key).and_then(|v| v.as_str())
    }

    pub fn metadata_u64(&self, key: &str) -> Option<u64> {
        self.header.metadata.get(key).and_then(|v| v.as_u64())
    }

    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.header.metadata.get(key).and_then(|v| v.as_f32())
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.header
            .tensor_infos
            .iter()
            .map(|t| t.name.as_str())
            .collect()
    }

    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.header.tensor_infos.iter().find(|t| t.name == name)
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.header.tensor_infos.iter().any(|t| t.name == name)
    }

    pub fn load_tensor(&self, name: &str) -> Result<Tensor, GgufError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| GgufError::MissingField(name.to_string()))?;

        let tensor_data_start = self.data_offset + info.offset;

        let shape: Vec<usize> = info.dimensions.iter().map(|&d| d as usize).collect();
        let n = shape.iter().product::<usize>();
        let raw = &self.mmap[tensor_data_start as usize..];
        let floats = dequantize_ggml(info.ggml_type, raw, n)?;
        Ok(Tensor::from_slice(&floats, &shape))
    }

    /// Raw tensor payload starting at this tensor's aligned offset.
    pub fn tensor_raw(&self, name: &str) -> Result<&[u8], GgufError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| GgufError::MissingField(name.to_string()))?;
        let tensor_data_start = (self.data_offset + info.offset) as usize;
        if tensor_data_start > self.mmap.len() {
            return Err(GgufError::MissingField(format!(
                "tensor '{name}' offset out of range"
            )));
        }
        Ok(&self.mmap[tensor_data_start..])
    }

    pub fn tensor_infos(&self) -> &[GgufTensorInfo] {
        &self.header.tensor_infos
    }
}

const QK_K: usize = 256;

fn dequantize_ggml(ty: GgmlType, raw: &[u8], n: usize) -> Result<Vec<f32>, GgufError> {
    match ty {
        GgmlType::F32 => {
            let bytes = n * 4;
            if raw.len() < bytes {
                return Err(GgufError::MissingField("truncated F32 tensor".into()));
            }
            Ok(raw[..bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        GgmlType::F16 => {
            if raw.len() < n * 2 {
                return Err(GgufError::MissingField("truncated F16 tensor".into()));
            }
            Ok(raw[..n * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect())
        }
        GgmlType::BF16 => {
            if raw.len() < n * 2 {
                return Err(GgufError::MissingField("truncated BF16 tensor".into()));
            }
            Ok(raw[..n * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect())
        }
        GgmlType::I8 => Ok((0..n)
            .map(|i| raw.get(i).copied().unwrap_or(0) as i8 as f32)
            .collect()),
        GgmlType::Q8_0 => Ok(dequant_q8_0(raw, n)),
        GgmlType::Q8_1 => Ok(dequant_q8_1(raw, n)),
        GgmlType::Q4_0 => Ok(dequant_q4_0(raw, n)),
        GgmlType::Q4_1 => Ok(dequant_q4_1(raw, n)),
        GgmlType::Q5_0 => Ok(dequant_q5_0(raw, n)),
        GgmlType::Q5_1 => Ok(dequant_q5_1(raw, n)),
        GgmlType::Q4K => Ok(dequant_q4_k(raw, n)),
        GgmlType::Q5K => Ok(dequant_q5_k(raw, n)),
        GgmlType::Q6K => Ok(dequant_q6_k(raw, n)),
        GgmlType::TQ1_0 => {
            crate::gguf_ternary::dequant_tq1_0(raw, n).map_err(GgufError::MissingField)
        }
        GgmlType::TQ2_0 => {
            crate::gguf_ternary::dequant_tq2_0(raw, n).map_err(GgufError::MissingField)
        }
        GgmlType::I2S => crate::gguf_ternary::dequant_i2_s(raw, n).map_err(GgufError::MissingField),
        other => Err(GgufError::InvalidGgmlType(other as u32)),
    }
}

fn dequant_q8_0(raw: &[u8], n: usize) -> Vec<f32> {
    let block_bytes = 2 + 32;
    let blocks = n.div_ceil(32);
    let mut result = Vec::with_capacity(n);
    for b in 0..blocks {
        let base = b * block_bytes;
        if base + block_bytes > raw.len() {
            break;
        }
        let scale = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        for &byte in &raw[base + 2..base + 34] {
            if result.len() >= n {
                break;
            }
            result.push(byte as i8 as f32 * scale);
        }
    }
    result
}

fn dequant_q8_1(raw: &[u8], n: usize) -> Vec<f32> {
    let block_bytes = 4 + 32;
    let blocks = n.div_ceil(32);
    let mut result = Vec::with_capacity(n);
    for b in 0..blocks {
        let base = b * block_bytes;
        if base + block_bytes > raw.len() {
            break;
        }
        let scale = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        for &byte in &raw[base + 4..base + 36] {
            if result.len() >= n {
                break;
            }
            result.push(byte as i8 as f32 * scale);
        }
    }
    result
}

fn dequant_q4_0(raw: &[u8], n: usize) -> Vec<f32> {
    let blocks = n.div_ceil(32);
    let mut floats = Vec::with_capacity(n);
    for b in 0..blocks {
        let base = b * 18;
        if base + 18 > raw.len() {
            break;
        }
        let scale = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let qs = &raw[base + 2..base + 18];
        for &byte in qs {
            floats.push(((byte & 0x0F) as i8 - 8) as f32 * scale);
        }
        for &byte in qs {
            floats.push((((byte >> 4) & 0x0F) as i8 - 8) as f32 * scale);
        }
    }
    floats.truncate(n);
    floats
}

fn dequant_q4_1(raw: &[u8], n: usize) -> Vec<f32> {
    let blocks = n.div_ceil(32);
    let mut floats = Vec::with_capacity(n);
    for b in 0..blocks {
        let base = b * 20;
        if base + 20 > raw.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let m = f16_to_f32(u16::from_le_bytes([raw[base + 2], raw[base + 3]]));
        let qs = &raw[base + 4..base + 20];
        for &byte in qs {
            floats.push(d * (byte & 0x0F) as f32 + m);
        }
        for &byte in qs {
            floats.push(d * ((byte >> 4) & 0x0F) as f32 + m);
        }
    }
    floats.truncate(n);
    floats
}

fn dequant_q5_0(raw: &[u8], n: usize) -> Vec<f32> {
    let blocks = n.div_ceil(32);
    let mut floats = Vec::with_capacity(n);
    for b in 0..blocks {
        let base = b * 22;
        if base + 22 > raw.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let qh = u32::from_le_bytes([raw[base + 2], raw[base + 3], raw[base + 4], raw[base + 5]]);
        let qs = &raw[base + 6..base + 22];
        for (j, &byte) in qs.iter().enumerate() {
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let x0 = ((byte as u32 & 0x0F) | xh_0) as i32 - 16;
            floats.push(x0 as f32 * d);
        }
        for (j, &byte) in qs.iter().enumerate() {
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let x1 = ((byte as u32 >> 4) | xh_1) as i32 - 16;
            floats.push(x1 as f32 * d);
        }
    }
    floats.truncate(n);
    floats
}

fn dequant_q5_1(raw: &[u8], n: usize) -> Vec<f32> {
    let blocks = n.div_ceil(32);
    let mut floats = Vec::with_capacity(n);
    for b in 0..blocks {
        let base = b * 24;
        if base + 24 > raw.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let m = f16_to_f32(u16::from_le_bytes([raw[base + 2], raw[base + 3]]));
        let qh = u32::from_le_bytes([raw[base + 4], raw[base + 5], raw[base + 6], raw[base + 7]]);
        let qs = &raw[base + 8..base + 24];
        for (j, &byte) in qs.iter().enumerate() {
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let x0 = (byte as u32 & 0x0F) | xh_0;
            floats.push(d * x0 as f32 + m);
        }
        for (j, &byte) in qs.iter().enumerate() {
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let x1 = (byte as u32 >> 4) | xh_1;
            floats.push(d * x1 as f32 + m);
        }
    }
    floats.truncate(n);
    floats
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequant_q4_k(raw: &[u8], n: usize) -> Vec<f32> {
    let block_bytes = 144;
    let blocks = n.div_ceil(QK_K);
    let mut y = vec![0.0f32; n];
    for i in 0..blocks {
        let base = i * block_bytes;
        if base + block_bytes > raw.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let min = f16_to_f32(u16::from_le_bytes([raw[base + 2], raw[base + 3]]));
        let scales = &raw[base + 4..base + 16];
        let qs = &raw[base + 16..base + 144];
        let mut q_off = 0usize;
        let mut is = 0usize;
        let mut out = i * QK_K;
        for _ in 0..4 {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc2, m2v) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2v as f32;
            for l in 0..32 {
                if out + l < n {
                    y[out + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - m1;
                }
            }
            for l in 0..32 {
                if out + 32 + l < n {
                    y[out + 32 + l] = d2 * (qs[q_off + l] >> 4) as f32 - m2;
                }
            }
            q_off += 32;
            is += 2;
            out += 64;
        }
    }
    y
}

fn dequant_q5_k(raw: &[u8], n: usize) -> Vec<f32> {
    let block_bytes = 176;
    let blocks = n.div_ceil(QK_K);
    let mut y = vec![0.0f32; n];
    for i in 0..blocks {
        let base = i * block_bytes;
        if base + block_bytes > raw.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let min = f16_to_f32(u16::from_le_bytes([raw[base + 2], raw[base + 3]]));
        let scales = &raw[base + 4..base + 16];
        let qh = &raw[base + 16..base + 48];
        let ql = &raw[base + 48..base + 176];
        let mut ql_off = 0usize;
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut out = i * QK_K;
        for _ in 0..4 {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc2, m2v) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2v as f32;
            for l in 0..32 {
                if out + l < n {
                    let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
                    y[out + l] = d1 * ((ql[ql_off + l] & 0x0F) + hi) as f32 - m1;
                }
            }
            for l in 0..32 {
                if out + 32 + l < n {
                    let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                    y[out + 32 + l] = d2 * ((ql[ql_off + l] >> 4) + hi) as f32 - m2;
                }
            }
            ql_off += 32;
            is += 2;
            out += 64;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    y
}

fn dequant_q6_k(raw: &[u8], n: usize) -> Vec<f32> {
    let block_bytes = 210;
    let blocks = n.div_ceil(QK_K);
    let mut y = vec![0.0f32; n];
    for i in 0..blocks {
        let base = i * block_bytes;
        if base + block_bytes > raw.len() {
            break;
        }
        let ql = &raw[base..base + 128];
        let qh = &raw[base + 128..base + 192];
        let sc = &raw[base + 192..base + 208];
        let d = f16_to_f32(u16::from_le_bytes([raw[base + 208], raw[base + 209]]));
        let mut ql_off = 0usize;
        let mut qh_off = 0usize;
        let mut sc_off = 0usize;
        let mut out = i * QK_K;
        for _ in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 3) << 4)) as i8 - 32;
                let q2 =
                    ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 =
                    ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i8 - 32;
                let s0 = sc[sc_off + is] as i8 as f32;
                let s2 = sc[sc_off + is + 2] as i8 as f32;
                let s4 = sc[sc_off + is + 4] as i8 as f32;
                let s6 = sc[sc_off + is + 6] as i8 as f32;
                if out + l < n {
                    y[out + l] = d * s0 * q1 as f32;
                }
                if out + l + 32 < n {
                    y[out + l + 32] = d * s2 * q2 as f32;
                }
                if out + l + 64 < n {
                    y[out + l + 64] = d * s4 * q3 as f32;
                }
                if out + l + 96 < n {
                    y[out + l + 96] = d * s6 * q4 as f32;
                }
            }
            out += 128;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
    }
    y
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mantissa = (h & 0x3FF) as u32;

    if exp == 0 {
        if mantissa == 0 {
            f32::from_bits(sign << 31)
        } else {
            // Subnormal: value = sign * mantissa * 2^-24. The bit-shift
            // normalization below underflows on the smallest subnormals.
            let v = (mantissa as f32) * 2f32.powi(-24);
            if sign == 1 {
                -v
            } else {
                v
            }
        }
    } else if exp == 31 {
        f32::from_bits((sign << 31) | 0x7F800000 | (mantissa << 13))
    } else {
        f32::from_bits((sign << 31) | ((exp + 127 - 15) << 23) | (mantissa << 13))
    }
}

impl GgufLoader {
    pub fn config_from_metadata(&self) -> Option<ModelConfig> {
        let arch = self.metadata_str("general.architecture")?;
        let architecture = crate::config::Architecture::from_gguf(arch);

        let prefix = format!("{}.", arch);
        let meta = self.metadata();

        let get_u64 = |key: &str| -> Option<u64> {
            meta.get(key)
                .or_else(|| meta.get(&format!("{}{}", prefix, key)))
                .and_then(|v| v.as_u64())
        };
        let get_f32 = |key: &str| -> Option<f32> {
            meta.get(key)
                .or_else(|| meta.get(&format!("{}{}", prefix, key)))
                .and_then(|v| v.as_f32())
        };
        let get_bool = |key: &str| -> Option<bool> {
            meta.get(key)
                .or_else(|| meta.get(&format!("{}{}", prefix, key)))
                .and_then(|v| v.as_bool())
        };

        let hidden_size = get_u64("embedding_length")? as usize;
        let num_layers = get_u64("block_count")? as usize;
        let num_heads = get_u64("attention.head_count")? as usize;
        let num_kv_heads = get_u64("attention.head_count_kv").map(|v| v as usize);
        let intermediate_size = get_u64("feed_forward_length")
            .map(|v| v as usize)
            .unwrap_or(hidden_size * 4);
        let max_seq_len = get_u64("context_length").unwrap_or(2048) as usize;
        let norm_eps = get_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = get_f32("rope.freq_base").unwrap_or(10000.0);
        let tie_word_embeddings = get_bool("tie_word_embeddings").unwrap_or_else(|| {
            matches!(architecture, crate::config::Architecture::BitNet)
                && !self.has_tensor("output.weight")
        });

        let vocab_size = meta
            .get("tokenizer.ggml.tokens")
            .and_then(|v: &MetadataValue| v.as_array())
            .map(|arr: &[MetadataValue]| arr.len())
            .unwrap_or(32000);

        let is_gemma2 = arch == "gemma2";
        let is_bitnet = matches!(architecture, crate::config::Architecture::BitNet);

        let activation = if is_bitnet {
            match meta
                .get(&format!("{prefix}hidden_activation"))
                .or_else(|| meta.get("hidden_activation"))
                .and_then(|v| v.as_str())
            {
                Some("relu2" | "relu_squared" | "squared_relu") | None => {
                    crate::config::Activation::Relu2Gated
                }
                Some("silu" | "swish") => crate::config::Activation::SiluGated,
                Some(_) => crate::config::Activation::Relu2Gated,
            }
        } else {
            architecture.default_activation()
        };
        let norm_type = if architecture.uses_rms_norm() {
            crate::config::NormType::RmsNorm
        } else {
            crate::config::NormType::LayerNorm
        };
        let use_rope = architecture.uses_rope();
        let position_embeddings = if architecture.uses_rope() {
            None
        } else {
            Some(max_seq_len)
        };
        let qk_norm = matches!(architecture, crate::config::Architecture::Gemma) && !is_gemma2;
        let sliding_window = get_u64("attention.sliding_window").map(|v| v as usize);
        let rope_scaling = parse_gguf_rope_scaling(meta, &prefix);
        let embed_scale = if matches!(arch, "gemma" | "gemma2") {
            Some((hidden_size as f32).sqrt())
        } else {
            None
        };

        Some(ModelConfig {
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads: Some(num_kv_heads.unwrap_or(num_heads)),
            intermediate_size,
            norm_eps,
            max_seq_len,
            rope_theta,
            tie_word_embeddings,
            sub_ln: is_bitnet,
            rope_scaling,
            architecture,
            activation,
            norm_type,
            use_rope,
            position_embeddings,
            qk_norm,
            sliding_window,
            head_dim: get_u64("attention.key_length").map(|v| v as usize),
            post_ffn_norm: is_gemma2,
            one_centered_norm: matches!(arch, "gemma" | "gemma2"),
            attn_logit_softcap: get_f32("attention.logit_softcapping"),
            final_logit_softcap: get_f32("final_logit_softcapping"),
            query_pre_attn_scalar: get_f32("attention.query_pre_attn_scalar"),
            embed_scale,
            post_attn_norm: is_gemma2,
            sliding_window_alternating: is_gemma2 && sliding_window.is_some(),
        })
    }
}

fn parse_gguf_rope_scaling(
    meta: &HashMap<String, MetadataValue>,
    prefix: &str,
) -> Option<crate::config::RopeScaling> {
    let get_str = |key: &str| -> Option<String> {
        meta.get(key)
            .or_else(|| meta.get(&format!("{prefix}{key}")))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
    };
    let get_f32 = |key: &str| -> Option<f32> {
        meta.get(key)
            .or_else(|| meta.get(&format!("{prefix}{key}")))
            .and_then(|v| v.as_f32())
    };
    let get_u64 = |key: &str| -> Option<u64> {
        meta.get(key)
            .or_else(|| meta.get(&format!("{prefix}{key}")))
            .and_then(|v| v.as_u64())
    };

    let rtype = get_str("rope.scaling.type")?;
    let factor = get_f32("rope.scaling.factor").unwrap_or(1.0);
    Some(crate::config::RopeScaling {
        r#type: rtype,
        factor,
        low_freq_factor: get_f32("rope.scaling.low_freq_factor"),
        high_freq_factor: get_f32("rope.scaling.high_freq_factor"),
        original_max_position_embeddings: get_u64("rope.scaling.original_context_length")
            .or_else(|| get_u64("rope.scaling.original_max_position_embeddings"))
            .map(|v| v as usize),
    })
}

pub struct GgufWeightMapper;

/// GGUF stores tensor dims in ggml `ne` order, which is the reverse of the
/// logical (torch) shape. The tensor DATA is laid out in torch row-major order
/// (the ggml `ne[0]` axis varies fastest, which matches a torch `[out, in]`
/// matrix's fastest axis), so converting to our `[out, in]` convention only
/// requires reversing the declared shape — no data movement. Rank-1 tensors
/// (norms, biases) are unchanged.
pub fn to_torch_layout(t: Tensor) -> Tensor {
    let mut shape = t.shape().to_vec();
    shape.reverse();
    t.reshape(&shape)
}

/// Undo a RoPE-half interleaving of attention q/k weights.
///
/// Only needed for GGUFs converted from models whose attention uses an
/// interleaved KQ layout (e.g. MPT/Bloom). Standard non-interleaved-RoPE
/// architectures (Llama/Gemma/SmolLM/Qwen) store `attn_q`/`attn_k` in plain
/// torch order and must NOT be run through this — doing so reorders the
/// projection rows and breaks the model (verified against official
/// Qwen2.5 GGUFs).
///
/// The tensor is `[out, in]` with `out == n_heads * head_dim`. For a torch
/// output row `r = h*head_dim + d` (`h` head, `d` dimension), the GGUF row is
/// `h*head_dim + 2*(d % (head_dim/2)) + (d / (head_dim/2))`. This returns a new
/// tensor with rows reordered to torch layout.
pub fn uninterleave_rope_heads(t: &Tensor, head_dim: usize) -> Tensor {
    let shape = t.shape();
    let out = shape[0];
    let inner = shape[1..].iter().product::<usize>().max(1);
    let half = head_dim / 2;
    let src = t.as_f32_slice();
    let mut dst = vec![0.0f32; out * inner];
    for r in 0..out {
        let d_lo = r % half;
        let d_hi = (r / half) % 2;
        let r_g = head_dim * (r / head_dim) + 2 * d_lo + d_hi;
        dst[r * inner..(r + 1) * inner].copy_from_slice(&src[r_g * inner..(r_g + 1) * inner]);
    }
    Tensor::from_slice(&dst, shape)
}

impl GgufWeightMapper {
    pub fn map_weight(name: &str) -> crate::loader::WeightTarget {
        if name == "token_embd.weight" {
            return crate::loader::WeightTarget::Embedding;
        }
        if name == "output_norm.weight" {
            return crate::loader::WeightTarget::FinalNorm;
        }
        if name == "output.weight" {
            return crate::loader::WeightTarget::LmHead;
        }
        if name == "output.bias" {
            return crate::loader::WeightTarget::LmHeadBias;
        }

        if let Some(rest) = name.strip_prefix("blk.") {
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() >= 2 {
                if let Ok(layer_idx) = parts[0].parse::<usize>() {
                    let weight_name = parts[1..].join(".");
                    return match weight_name.as_str() {
                        "attn_q.weight" => crate::loader::WeightTarget::AttentionQ { layer_idx },
                        "attn_k.weight" => crate::loader::WeightTarget::AttentionK { layer_idx },
                        "attn_v.weight" => crate::loader::WeightTarget::AttentionV { layer_idx },
                        "attn_output.weight" => {
                            crate::loader::WeightTarget::AttentionO { layer_idx }
                        }
                        "attn_q.bias" => crate::loader::WeightTarget::AttentionQBias { layer_idx },
                        "attn_k.bias" => crate::loader::WeightTarget::AttentionKBias { layer_idx },
                        "attn_v.bias" => crate::loader::WeightTarget::AttentionVBias { layer_idx },
                        "ffn_gate.weight" => crate::loader::WeightTarget::FfnGate { layer_idx },
                        "ffn_down.weight" => crate::loader::WeightTarget::FfnDown { layer_idx },
                        "ffn_up.weight" => crate::loader::WeightTarget::FfnUp { layer_idx },
                        "attn_norm.weight" => crate::loader::WeightTarget::AttnNorm { layer_idx },
                        "post_attention_norm.weight" => {
                            crate::loader::WeightTarget::PostAttnNorm { layer_idx }
                        }
                        "ffn_norm.weight" => crate::loader::WeightTarget::FfnNorm { layer_idx },
                        "ffn_post_norm.weight" | "post_ffw_norm.weight" => {
                            crate::loader::WeightTarget::PostFfnNorm { layer_idx }
                        }
                        "attn_sub_norm.weight" => {
                            crate::loader::WeightTarget::AttnSubNorm { layer_idx }
                        }
                        "ffn_sub_norm.weight" => {
                            crate::loader::WeightTarget::FfnSubNorm { layer_idx }
                        }
                        _ => crate::loader::WeightTarget::Unknown(name.to_string()),
                    };
                }
            }
        }

        crate::loader::WeightTarget::Unknown(name.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitllm_tensor::DType;

    fn write_u8(buf: &mut Vec<u8>, v: u8) {
        buf.push(v);
    }

    fn write_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
        write_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_metadata_kv(buf: &mut Vec<u8>, key: &str, value: &MetadataValue) {
        write_gguf_string(buf, key);
        match value {
            MetadataValue::Uint64(v) => {
                write_u32(buf, 10);
                write_u64(buf, *v);
            }
            MetadataValue::Float32(v) => {
                write_u32(buf, 6);
                buf.extend_from_slice(&v.to_le_bytes());
            }
            MetadataValue::String(v) => {
                write_u32(buf, 8);
                write_gguf_string(buf, v);
            }
            MetadataValue::Bool(v) => {
                write_u32(buf, 7);
                write_u8(buf, if *v { 1 } else { 0 });
            }
            _ => panic!("unsupported test value type"),
        }
    }

    fn create_test_gguf(f32_tensors: Vec<(&str, Vec<f32>)>) -> Vec<u8> {
        let mut buf = Vec::new();

        write_u32(&mut buf, GGUF_MAGIC);
        write_u32(&mut buf, 3);

        let tensor_count = f32_tensors.len() as u64;
        let metadata = vec![
            (
                "general.architecture".to_string(),
                MetadataValue::String("llama".to_string()),
            ),
            ("llama.block_count".to_string(), MetadataValue::Uint64(2)),
            (
                "llama.embedding_length".to_string(),
                MetadataValue::Uint64(64),
            ),
            (
                "llama.attention.head_count".to_string(),
                MetadataValue::Uint64(4),
            ),
            ("general.alignment".to_string(), MetadataValue::Uint64(32)),
        ];

        write_u64(&mut buf, tensor_count);
        write_u64(&mut buf, metadata.len() as u64);

        for (key, value) in &metadata {
            write_metadata_kv(&mut buf, key, value);
        }

        let alignment = 32u64;
        let mut current_offset = 0u64;

        for (name, data) in &f32_tensors {
            write_gguf_string(&mut buf, name);
            let n_dims = if data.len() > 1 { 2 } else { 1 };
            write_u32(&mut buf, n_dims);
            if n_dims == 2 {
                let rows = 1u64;
                let cols = data.len() as u64;
                write_u64(&mut buf, rows);
                write_u64(&mut buf, cols);
            } else {
                write_u64(&mut buf, data.len() as u64);
            }
            write_u32(&mut buf, GgmlType::F32 as u32);
            write_u64(&mut buf, current_offset);
            current_offset += (data.len() * 4) as u64;
        }

        let header_end = buf.len() as u64;
        let data_start = align_offset(header_end, alignment);
        let padding = (data_start - header_end) as usize;
        buf.extend(std::iter::repeat_n(0u8, padding));

        for (_name, data) in &f32_tensors {
            for val in data {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }

        buf
    }

    #[test]
    fn test_gguf_magic_and_version() {
        let data = create_test_gguf(vec![]);
        let loader = GgufLoader::load_from_bytes(&data).unwrap();
        assert_eq!(loader.header().version, 3);
        assert_eq!(loader.header().tensor_count, 0);
    }

    #[test]
    fn test_gguf_metadata() {
        let data = create_test_gguf(vec![]);
        let loader = GgufLoader::load_from_bytes(&data).unwrap();
        assert_eq!(loader.metadata_str("general.architecture"), Some("llama"));
        assert_eq!(loader.metadata_u64("llama.block_count"), Some(2));
        assert_eq!(loader.metadata_u64("llama.embedding_length"), Some(64));
    }

    #[test]
    fn test_gguf_tensor_loading() {
        let data = create_test_gguf(vec![
            ("token_embd.weight", vec![1.0, 2.0, 3.0, 4.0]),
            ("output_norm.weight", vec![0.5, -0.5]),
        ]);
        let loader = GgufLoader::load_from_bytes(&data).unwrap();

        assert!(loader.has_tensor("token_embd.weight"));
        assert!(loader.has_tensor("output_norm.weight"));
        assert!(!loader.has_tensor("nonexistent"));

        let t = loader.load_tensor("token_embd.weight").unwrap();
        assert_eq!(t.shape(), &[1, 4]);
        assert_eq!(t.dtype(), DType::F32);
        assert!((t.get_flat_f32(0) - 1.0).abs() < 1e-6);
        assert!((t.get_flat_f32(3) - 4.0).abs() < 1e-6);

        let t2 = loader.load_tensor("output_norm.weight").unwrap();
        assert_eq!(t2.shape(), &[1, 2]);
        assert!((t2.get_flat_f32(0) - 0.5).abs() < 1e-6);
        assert!((t2.get_flat_f32(1) - (-0.5)).abs() < 1e-6);
    }

    #[test]
    fn test_config_from_metadata() {
        let data = create_test_gguf(vec![]);
        let loader = GgufLoader::load_from_bytes(&data).unwrap();
        let config = loader.config_from_metadata().unwrap();
        assert_eq!(config.num_layers, 2);
        assert_eq!(config.hidden_size, 64);
        assert_eq!(config.num_heads, 4);
    }

    #[test]
    fn test_weight_mapper() {
        assert_eq!(
            GgufWeightMapper::map_weight("token_embd.weight"),
            crate::loader::WeightTarget::Embedding
        );
        assert_eq!(
            GgufWeightMapper::map_weight("output_norm.weight"),
            crate::loader::WeightTarget::FinalNorm
        );
        assert_eq!(
            GgufWeightMapper::map_weight("output.weight"),
            crate::loader::WeightTarget::LmHead
        );
        assert_eq!(
            GgufWeightMapper::map_weight("blk.0.attn_q.weight"),
            crate::loader::WeightTarget::AttentionQ { layer_idx: 0 }
        );
        assert_eq!(
            GgufWeightMapper::map_weight("blk.3.ffn_gate.weight"),
            crate::loader::WeightTarget::FfnGate { layer_idx: 3 }
        );
        assert_eq!(
            GgufWeightMapper::map_weight("blk.7.ffn_down.weight"),
            crate::loader::WeightTarget::FfnDown { layer_idx: 7 }
        );
        assert_eq!(
            GgufWeightMapper::map_weight("blk.1.attn_norm.weight"),
            crate::loader::WeightTarget::AttnNorm { layer_idx: 1 }
        );
        assert_eq!(
            GgufWeightMapper::map_weight("blk.5.ffn_norm.weight"),
            crate::loader::WeightTarget::FfnNorm { layer_idx: 5 }
        );
    }

    #[test]
    fn test_invalid_magic() {
        let mut data = vec![0u8; 64];
        data[0..4].copy_from_slice(b"FAIL");
        assert!(GgufLoader::load_from_bytes(&data).is_err());
    }

    #[test]
    fn test_to_torch_layout() {
        // GGUF declares dims in ggml ne order (reversed vs torch) but stores
        // tensor data in torch row-major order. Converting to our [out, in]
        // convention reverses the shape without moving data: a declared
        // [2, 3] tensor holding torch row-major data [1..6] is a [3, 2] torch
        // matrix with rows [1,2], [3,4], [5,6].
        let gguf_layout = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let torch_layout = to_torch_layout(gguf_layout);
        assert_eq!(torch_layout.shape(), &[3, 2]);
        assert_eq!(torch_layout.as_f32_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        // Rank-1 tensors (norms/biases) are untouched.
        let norm = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]);
        assert_eq!(to_torch_layout(norm.clone()).shape(), &[3]);
        assert_eq!(to_torch_layout(norm).as_f32_slice(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_uninterleave_rope_heads() {
        // head_dim = 4, n_heads = 2, in = 3. GGUF interleaves the RoPE halves:
        // torch row (h, d0) -> gguf (h, 2*d0), torch (h, d0 + hd/2) -> gguf (h, 2*d0 + 1).
        let hd = 4usize;
        let n = 8usize;
        let data: Vec<f32> = (0..n * 3).map(|i| i as f32).collect();
        let mut gg_data = vec![0.0f32; n * 3];
        for r in 0..n {
            let d_lo = r % (hd / 2);
            let d_hi = (r / (hd / 2)) % 2;
            let r_g = hd * (r / hd) + 2 * d_lo + d_hi;
            gg_data[r_g * 3..(r_g + 1) * 3].copy_from_slice(&data[r * 3..(r + 1) * 3]);
        }
        let gg = Tensor::from_slice(&gg_data, &[8, 3]);
        let restored = uninterleave_rope_heads(&gg, hd);
        assert_eq!(restored.as_f32_slice(), &data);
    }

    #[test]
    fn test_tensor_not_found() {
        let data = create_test_gguf(vec![("a.weight", vec![1.0])]);
        let loader = GgufLoader::load_from_bytes(&data).unwrap();
        assert!(loader.load_tensor("nonexistent").is_err());
    }

    #[test]
    fn test_tensor_names() {
        let data = create_test_gguf(vec![("a.weight", vec![1.0]), ("b.weight", vec![2.0])]);
        let loader = GgufLoader::load_from_bytes(&data).unwrap();
        let names = loader.tensor_names();
        assert_eq!(names.len(), 2);
        assert!(names.contains(&"a.weight"));
        assert!(names.contains(&"b.weight"));
    }

    impl GgufLoader {
        fn load_from_bytes(data: &[u8]) -> Result<Self, GgufError> {
            use std::io::Write;
            let dir = std::env::temp_dir().join("bitllm_gguf_test");
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join(format!("test_{:?}.gguf", std::thread::current().id()));
            let mut f = File::create(&path).unwrap();
            f.write_all(data).unwrap();
            drop(f);

            let result = GgufLoader::load(&path);
            std::fs::remove_file(&path).ok();
            result
        }
    }
}
