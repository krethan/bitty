//! Owned or memory-mapped tensor buffers.
//!
//! Packed checkpoint load can keep weight bytes in an [`memmap2::Mmap`] instead
//! of copying them onto the heap. [`ByteStorage`] is the `u8` backing store
//! used by [`crate::QuantizedTensor`]. Typed stores ([`I8Storage`],
//! [`U16Storage`], [`F32Storage`]) re-interpret mapped bytes only after
//! alignment, length, and little-endian checks; otherwise the loader copies
//! into an owned `Vec`. Unaligned slice casts are never performed.

use memmap2::Mmap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::ops::{Deref, Range};
use std::sync::Arc;

/// Shared mmap plus a validated byte range inside it.
#[derive(Clone)]
pub struct MappedRegion {
    mmap: Arc<Mmap>,
    range: Range<usize>,
}

impl MappedRegion {
    /// Bind `range` to `mmap`. Returns `None` when the range is out of bounds.
    pub fn new(mmap: Arc<Mmap>, range: Range<usize>) -> Option<Self> {
        if range.start > range.end || range.end > mmap.len() {
            return None;
        }
        Some(Self { mmap, range })
    }

    /// Bytes covered by this region.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.mmap[self.range.clone()]
    }

    /// Drop resident pages covering bytes `[start, end)` of this region.
    ///
    /// Only whole pages inside the range are released. The mapping is a
    /// read-only file view, so any later access simply faults the same bytes
    /// back in. Used after a table has been transcoded into another buffer.
    pub fn release_pages(&self, start: usize, end: usize) {
        #[cfg(target_os = "linux")]
        {
            const PAGE: usize = 4096;
            let base = self.mmap.as_ptr() as usize;
            let lo = (base + self.range.start + start).next_multiple_of(PAGE);
            let hi = (base + self.range.start + end.min(self.range.len())) & !(PAGE - 1);
            if hi > lo {
                // SAFETY: `Mmap` is a read-only shared file mapping; dropping
                // its clean pages cannot change the bytes observed later.
                let _ = unsafe {
                    self.mmap.unchecked_advise_range(
                        memmap2::UncheckedAdvice::DontNeed,
                        lo - base,
                        hi - lo,
                    )
                };
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (start, end);
    }
}

impl fmt::Debug for MappedRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedRegion")
            .field("start", &self.range.start)
            .field("len", &(self.range.end - self.range.start))
            .finish()
    }
}

/// Packed `u8` bytes: heap `Vec` or a slice of an `Arc<Mmap>`.
#[derive(Clone)]
pub enum ByteStorage {
    /// Heap-owned bytes (quantize path, eager load, unaligned fallback).
    Owned(Vec<u8>),
    /// Zero-copy view into a mapped checkpoint file.
    Mapped(MappedRegion),
}

impl ByteStorage {
    /// Heap copy of `bytes`.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }

    /// Map `range` of `mmap`. The range must already be bounds-checked.
    pub fn mapped(mmap: Arc<Mmap>, range: Range<usize>) -> Option<Self> {
        MappedRegion::new(mmap, range).map(Self::Mapped)
    }

    /// Borrow the packed bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mapped(m) => m.as_slice(),
        }
    }

    /// True when these bytes are a view into an mmap, with no heap copy.
    #[inline]
    pub fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped(_))
    }

    /// Copy into an owned `Vec`. Mapped buffers clone their bytes.
    pub fn to_vec(&self) -> Vec<u8> {
        self.as_slice().to_vec()
    }
}

impl Default for ByteStorage {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl Deref for ByteStorage {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for ByteStorage {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl From<Vec<u8>> for ByteStorage {
    fn from(v: Vec<u8>) -> Self {
        Self::Owned(v)
    }
}

impl From<&[u8]> for ByteStorage {
    fn from(v: &[u8]) -> Self {
        Self::Owned(v.to_vec())
    }
}

impl PartialEq for ByteStorage {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for ByteStorage {}

impl PartialEq<Vec<u8>> for ByteStorage {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<[u8]> for ByteStorage {
    fn eq(&self, other: &[u8]) -> bool {
        self.as_slice() == other
    }
}

impl fmt::Debug for ByteStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ByteStorage")
            .field("len", &self.len())
            .field("mapped", &self.is_mapped())
            .finish()
    }
}

impl Serialize for ByteStorage {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ByteStorage {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        Ok(Self::Owned(bytes))
    }
}

fn host_is_little_endian() -> bool {
    cfg!(target_endian = "little")
}

fn ptr_aligned<T>(bytes: &[u8]) -> bool {
    (bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>())
}

/// Reinterpret `bytes` as `[T]` only when length and alignment allow it.
///
/// # Safety
///
/// `T` must be a plain integer/float whose every bit pattern is valid, and the
/// caller must have verified little-endian layout for multi-byte `T`.
unsafe fn cast_aligned<T>(bytes: &[u8]) -> Option<&[T]> {
    let size = std::mem::size_of::<T>();
    if size == 0 || !bytes.len().is_multiple_of(size) || !ptr_aligned::<T>(bytes) {
        return None;
    }
    let len = bytes.len() / size;
    Some(std::slice::from_raw_parts(bytes.as_ptr() as *const T, len))
}

macro_rules! typed_storage {
    ($name:ident, $elem:ty, $decode:expr) => {
        /// Owned or mapped typed buffer. Mapped views are created only after
        /// alignment and endianness checks.
        #[derive(Clone)]
        pub enum $name {
            /// Heap-owned elements.
            Owned(Vec<$elem>),
            /// Zero-copy view into a mapped checkpoint. The `Arc<Mmap>` keeps
            /// the mapping alive for the lifetime of this value.
            Mapped(MappedRegion),
        }

        impl $name {
            /// Heap copy of `values`.
            pub fn from_vec(values: Vec<$elem>) -> Self {
                Self::Owned(values)
            }

            /// Decode little-endian elements from `bytes` into an owned `Vec`.
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                let size = std::mem::size_of::<$elem>();
                if size == 0 || !bytes.len().is_multiple_of(size) {
                    return None;
                }
                let mut out = Vec::with_capacity(bytes.len() / size);
                for chunk in bytes.chunks_exact(size) {
                    out.push($decode(chunk));
                }
                Some(Self::Owned(out))
            }

            /// Map `range` when the slice is aligned for `$elem` and the host
            /// is little-endian. Returns `None` when a copy fallback is required.
            pub fn mapped(mmap: Arc<Mmap>, range: Range<usize>) -> Option<Self> {
                if !host_is_little_endian() {
                    return None;
                }
                let region = MappedRegion::new(mmap, range)?;
                // SAFETY: `$elem` is an integer or IEEE float; we verified
                // length, alignment, and little-endian host order.
                unsafe { cast_aligned::<$elem>(region.as_slice()) }?;
                Some(Self::Mapped(region))
            }

            /// Borrow the elements.
            #[inline]
            pub fn as_slice(&self) -> &[$elem] {
                match self {
                    Self::Owned(v) => v.as_slice(),
                    Self::Mapped(m) => {
                        // SAFETY: `mapped` constructor verified alignment,
                        // length, and little-endian layout. The mmap stays
                        // alive through `MappedRegion`.
                        unsafe {
                            cast_aligned::<$elem>(m.as_slice())
                                .expect("mapped typed storage lost alignment")
                        }
                    }
                }
            }

            /// True when these elements are a view into an mmap.
            #[inline]
            pub fn is_mapped(&self) -> bool {
                matches!(self, Self::Mapped(_))
            }

            /// Copy into an owned `Vec`.
            pub fn to_vec(&self) -> Vec<$elem> {
                self.as_slice().to_vec()
            }

            /// Release resident mmap pages for elements `[start, end)`.
            /// No-op for heap storage.
            pub fn release_mapped_pages(&self, start: usize, end: usize) {
                if let Self::Mapped(m) = self {
                    let size = std::mem::size_of::<$elem>();
                    m.release_pages(start * size, end * size);
                }
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::Owned(Vec::new())
            }
        }

        impl Deref for $name {
            type Target = [$elem];

            #[inline]
            fn deref(&self) -> &[$elem] {
                self.as_slice()
            }
        }

        impl AsRef<[$elem]> for $name {
            #[inline]
            fn as_ref(&self) -> &[$elem] {
                self.as_slice()
            }
        }

        impl From<Vec<$elem>> for $name {
            fn from(v: Vec<$elem>) -> Self {
                Self::Owned(v)
            }
        }

        impl PartialEq for $name {
            fn eq(&self, other: &Self) -> bool {
                self.as_slice() == other.as_slice()
            }
        }

        impl Eq for $name {}

        impl PartialEq<Vec<$elem>> for $name {
            fn eq(&self, other: &Vec<$elem>) -> bool {
                self.as_slice() == other.as_slice()
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("len", &self.len())
                    .field("mapped", &self.is_mapped())
                    .finish()
            }
        }
    };
}

typed_storage!(I8Storage, i8, |chunk: &[u8]| chunk[0] as i8);
typed_storage!(U16Storage, u16, |chunk: &[u8]| u16::from_le_bytes([
    chunk[0], chunk[1]
]));
typed_storage!(F32Storage, f32, |chunk: &[u8]| f32::from_le_bytes([
    chunk[0], chunk[1], chunk[2], chunk[3]
]));

impl I8Storage {
    /// Copy raw bytes as `i8` (two's complement bit pattern).
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self::Owned(bytes.iter().map(|&b| b as i8).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn owned_byte_storage_derefs_to_slice() {
        let s = ByteStorage::from(vec![1u8, 2, 3]);
        assert_eq!(&*s, &[1, 2, 3]);
        assert!(!s.is_mapped());
        assert_eq!(s.as_slice(), &[1, 2, 3]);
    }

    #[test]
    fn mapped_u16_requires_alignment() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "bitty_storage_align_{:?}",
            std::thread::current().id()
        ));
        let mut bytes = vec![0u8; 8];
        bytes[0] = 0x11;
        bytes[1] = 0x00;
        bytes[2] = 0x22;
        bytes[3] = 0x00;
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&bytes).unwrap();
        }
        let file = File::open(&path).unwrap();
        let mmap = Arc::new(unsafe { Mmap::map(&file).unwrap() });
        let aligned = U16Storage::mapped(Arc::clone(&mmap), 0..4).expect("offset 0 is aligned");
        assert!(aligned.is_mapped());
        assert_eq!(aligned.as_slice(), &[0x0011, 0x0022]);

        let unaligned = U16Storage::mapped(Arc::clone(&mmap), 1..5);
        assert!(unaligned.is_none(), "unaligned u16 map must fall back");

        let copied = U16Storage::from_le_bytes(&mmap[1..5]).unwrap();
        assert!(!copied.is_mapped());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn mapped_i8_accepts_odd_offset() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "bitty_storage_i8_{:?}",
            std::thread::current().id()
        ));
        std::fs::write(&path, [0u8, 0xff, 0x7f]).unwrap();
        let file = File::open(&path).unwrap();
        let mmap = Arc::new(unsafe { Mmap::map(&file).unwrap() });
        let mapped = I8Storage::mapped(mmap, 1..3).unwrap();
        assert_eq!(mapped.as_slice(), &[-1i8, 127]);
        std::fs::remove_file(&path).ok();
    }
}
