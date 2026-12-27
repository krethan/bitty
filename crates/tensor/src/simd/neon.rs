use std::arch::aarch64::*;

pub fn detect_simd_info() -> &'static str {
    "neon"
}

/// NEON per-byte popcount using VQTBX1 nibble LUT.
/// Each 16 input bytes produce 16 byte popcounts (widened to u32).
#[target_feature(enable = "neon")]
unsafe fn xnor_popcount_1bit_neon(a: *const u8, b: *const u8, popcounts: *mut u32, n_bytes: usize) {
    let lut = vld1q_u8([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4].as_ptr());
    let low_mask = vdupq_n_u8(0x0F);
    let all_ones = vdupq_n_u8(0xFF);

    let chunks = n_bytes / 16;
    for i in 0..chunks {
        let off = i * 16;
        let va = vld1q_u8(a.add(off));
        let vb = vld1q_u8(b.add(off));
        let xnor = vbicq_u8(all_ones, veorq_u8(va, vb));

        let lo = vandq_u8(xnor, low_mask);
        let hi = vshrq_n_u8::<4>(xnor);
        let counts = vaddq_u8(vqtbl1q_u8(lut, lo), vqtbl1q_u8(lut, hi));

        // Widen byte popcounts to u32 and store.
        let lo16 = vmovl_u8(vget_low_u8(counts));
        let hi16 = vmovl_u8(vget_high_u8(counts));
        vst1q_u32(
            popcounts.add(off) as *mut u32,
            vmovl_u16(vget_low_u16(lo16)),
        );
        vst1q_u32(
            popcounts.add(off + 4) as *mut u32,
            vmovl_u16(vget_high_u16(lo16)),
        );
        vst1q_u32(
            popcounts.add(off + 8) as *mut u32,
            vmovl_u16(vget_low_u16(hi16)),
        );
        vst1q_u32(
            popcounts.add(off + 12) as *mut u32,
            vmovl_u16(vget_high_u16(hi16)),
        );
    }

    let offset = chunks * 16;
    for i in offset..n_bytes {
        *popcounts.add(i) = (!*a.add(i) ^ *b.add(i)).count_ones();
    }
}

pub fn xnor_popcount_1bit(a: &[u8], b: &[u8], popcounts: &mut [u32], n_bits: usize) {
    let n_bytes = n_bits.div_ceil(8);
    assert_eq!(a.len(), n_bytes);
    assert_eq!(b.len(), n_bytes);
    assert_eq!(popcounts.len(), n_bytes);

    if n_bytes >= 16 {
        unsafe { xnor_popcount_1bit_neon(a.as_ptr(), b.as_ptr(), popcounts.as_mut_ptr(), n_bytes) };
    } else {
        for i in 0..n_bytes {
            popcounts[i] = (!a[i] ^ b[i]).count_ones();
        }
    }

    let rem = n_bits % 8;
    if rem != 0 {
        let mask = (1u8 << rem) - 1;
        popcounts[n_bytes - 1] = ((!a[n_bytes - 1] ^ b[n_bytes - 1]) & mask).count_ones();
    }
}

/// NEON total XNOR+popcount: 16 bytes per iteration, u32 lane accumulators
/// with `vaddvq_u32` horizontal sum. No intermediate buffer.
#[target_feature(enable = "neon")]
unsafe fn xnor_popcount_total_1bit_neon(a: *const u8, b: *const u8, n_bytes: usize) -> u64 {
    let lut = vld1q_u8([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4].as_ptr());
    let low_mask = vdupq_n_u8(0x0F);
    let all_ones = vdupq_n_u8(0xFF);

    // Two accumulators for ILP.
    let mut acc0 = vdupq_n_u32(0);
    let mut acc1 = vdupq_n_u32(0);

    let chunks = n_bytes / 32;
    let mut i = 0;
    while i < chunks {
        let off0 = i * 32;
        let off1 = off0 + 16;

        // Chunk 0.
        let va0 = vld1q_u8(a.add(off0));
        let vb0 = vld1q_u8(b.add(off0));
        let xnor0 = vbicq_u8(all_ones, veorq_u8(va0, vb0));
        let lo0 = vandq_u8(xnor0, low_mask);
        let hi0 = vshrq_n_u8::<4>(xnor0);
        let counts0 = vaddq_u8(vqtbl1q_u8(lut, lo0), vqtbl1q_u8(lut, hi0));
        acc0 = vaddq_u32(acc0, vpaddlq_u16(vmovl_u8(vget_low_u8(counts0))));
        acc0 = vaddq_u32(acc0, vpaddlq_u16(vmovl_u8(vget_high_u8(counts0))));

        // Chunk 1.
        let va1 = vld1q_u8(a.add(off1));
        let vb1 = vld1q_u8(b.add(off1));
        let xnor1 = vbicq_u8(all_ones, veorq_u8(va1, vb1));
        let lo1 = vandq_u8(xnor1, low_mask);
        let hi1 = vshrq_n_u8::<4>(xnor1);
        let counts1 = vaddq_u8(vqtbl1q_u8(lut, lo1), vqtbl1q_u8(lut, hi1));
        acc1 = vaddq_u32(acc1, vpaddlq_u16(vmovl_u8(vget_low_u8(counts1))));
        acc1 = vaddq_u32(acc1, vpaddlq_u16(vmovl_u8(vget_high_u8(counts1))));

        i += 1;
    }

    let total32 = vaddvq_u32(vaddq_u32(acc0, acc1));
    let mut total = total32 as u64;

    // Handle remaining 16-byte chunk.
    let offset = chunks * 32;
    if offset + 16 <= n_bytes {
        let va = vld1q_u8(a.add(offset));
        let vb = vld1q_u8(b.add(offset));
        let xnor = vbicq_u8(all_ones, veorq_u8(va, vb));
        let lo = vandq_u8(xnor, low_mask);
        let hi = vshrq_n_u8::<4>(xnor);
        let counts = vaddq_u8(vqtbl1q_u8(lut, lo), vqtbl1q_u8(lut, hi));
        let s0 = vpaddlq_u16(vmovl_u8(vget_low_u8(counts)));
        let s1 = vpaddlq_u16(vmovl_u8(vget_high_u8(counts)));
        total += vaddvq_u32(vaddq_u32(s0, s1)) as u64;
    }

    // Scalar tail for bytes not covered by 32-byte or 16-byte chunks.
    let simd_end = if offset + 16 <= n_bytes {
        offset + 16
    } else {
        offset
    };
    for i in simd_end..n_bytes {
        total += (!*a.add(i) ^ *b.add(i)).count_ones() as u64;
    }
    total
}

pub fn xnor_popcount_total_1bit(a: &[u8], b: &[u8], n_bits: usize) -> u64 {
    let n_bytes = n_bits.div_ceil(8);
    assert_eq!(a.len(), n_bytes);
    assert_eq!(b.len(), n_bytes);

    let rem = n_bits % 8;
    let full_bytes = if rem != 0 { n_bytes - 1 } else { n_bytes };

    let mut total: u64 = if full_bytes >= 16 {
        unsafe { xnor_popcount_total_1bit_neon(a.as_ptr(), b.as_ptr(), full_bytes) }
    } else {
        let mut t = 0u64;
        for i in 0..full_bytes {
            t += (!a[i] ^ b[i]).count_ones() as u64;
        }
        t
    };

    if rem != 0 {
        let mask = (1u8 << rem) - 1;
        total += ((!a[full_bytes] ^ b[full_bytes]) & mask).count_ones() as u64;
    }
    total
}

pub fn xnor_popcount_2bit(a: &[u8], b: &[u8], out: &mut [u8], n: usize) {
    for i in 0..n {
        let byte_a = a[i / 4];
        let byte_b = b[i / 4];
        let shift = (i % 4) * 2;
        let bits_a = (byte_a >> shift) & 0x03;
        let bits_b = (byte_b >> shift) & 0x03;

        let w_a: f32 = match bits_a {
            0x01 => 1.0f32,
            0x02 => -1.0f32,
            _ => 0.0f32,
        };
        let w_b: f32 = match bits_b {
            0x01 => 1.0f32,
            0x02 => -1.0f32,
            _ => 0.0f32,
        };

        let byte_idx = i / 8;
        let bit_pos = i % 8;
        if w_a * w_b > 0.0 {
            out[byte_idx] |= 1 << bit_pos;
        }
    }
}
