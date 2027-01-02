//! Pure-Rust zero-dependency `Qwen3` GGUF (`Mei-15M`) inference engine and Radix/Prefix-Trie
//! KV-Cache (`Q8_0 × Q8_0` AVX2 / NEON / scalar SIMD).
//!
//! Designed for real-time cross-platform IME decoding:
//! - Loads `F16`, `Q8_0`, or `Q4_K_M` (`Q4_K` + `Q6_K`) GGUF v2/v3 files directly with zero
//!   external C/C++ libraries, normalizing 2D weights into cache-aligned `Q8_0` blocks (`f32`
//!   scales + 32-byte `i8` blocks) at load time so runtime execution uses one unified kernel.
//! - Extracts the `10,240` pure single-char BMP + `<0x00>..<0xFF>` byte-fallback vocabulary
//!   from GGUF metadata into an $O(1)$ `[u16; 65536]` lookup table (`0` heap allocs per char).
//! - Maintains a bounded Radix Prefix-Trie KV-Cache (`[layer][slot][kv_dim]`) where context
//!   prefixes and multi-candidate branches share ancestor KV slots with zero KV copying and
//!   evaluate sibling frontier tokens in a single batched matrix-matrix pass.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_Q6_K: u32 = 14;

const Q8_BLOCK_LEN: usize = 32;
const QK_K: usize = 256;

/// Maximum KV-Cache tree nodes retained per thread workspace (`1024 * 12 * 2 * 128 * 4B ≈ 12.0 MiB`).
const MAX_CACHE_NODES: usize = 1024;
/// Maximum frontier nodes keeping materialized `[V]` log-softmax tables (`256 * 10240 * 4B ≈ 10.0 MiB`).
const MAX_LOGPROB_SLOTS: usize = 256;

static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub enum NeuralError {
    Io(std::io::Error),
    InvalidGguf(&'static str),
    MissingMetadata(&'static str),
    MissingTensor(String),
    UnsupportedArch(String),
    UnsupportedTensorType { name: String, ggml_type: u32 },
}

impl fmt::Display for NeuralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidGguf(msg) => write!(f, "invalid GGUF image: {msg}"),
            Self::MissingMetadata(k) => write!(f, "missing GGUF metadata key: {k}"),
            Self::MissingTensor(t) => write!(f, "missing GGUF tensor: {t}"),
            Self::UnsupportedArch(a) => write!(f, "unsupported GGUF architecture: {a}"),
            Self::UnsupportedTensorType { name, ggml_type } => {
                write!(f, "unsupported ggml tensor type {ggml_type} on {name}")
            }
        }
    }
}

impl std::error::Error for NeuralError {}

impl From<std::io::Error> for NeuralError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Exact IEEE-754 binary16 -> binary32 conversion.
#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16 -> normalized f32
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Packed quantized activation buffer (`qs` strictly in `[-127, 127]` so AVX2
/// `_mm256_sign_epi8` + `_mm256_maddubs_epi16` never wraps `-128` or overflows `i16`).
/// Separating 32-byte `qs` blocks from `f32` `scales` avoids 28-byte struct alignment padding
/// (36 bytes/block instead of 64 bytes/block, keeping batched activations L1D-resident).
#[derive(Default)]
pub(crate) struct ActBuf {
    pub qs: Vec<i8>,
    pub scales: Vec<f32>,
}

impl ActBuf {
    #[inline]
    pub fn ensure_blocks(&mut self, total_blocks: usize) {
        let q_len = total_blocks * Q8_BLOCK_LEN;
        if self.qs.len() < q_len {
            self.qs.resize(q_len, 0);
        }
        if self.scales.len() < total_blocks {
            self.scales.resize(total_blocks, 0.0);
        }
    }
}

#[inline]
fn ensure_f32_len(buf: &mut Vec<f32>, needed: usize) {
    if buf.len() < needed {
        buf.resize(needed, 0.0);
    }
}

#[inline]
fn quantize_act_row_scalar(src: &[f32], dst_qs: &mut [i8], dst_scales: &mut [f32]) {
    debug_assert_eq!(src.len(), dst_scales.len() * Q8_BLOCK_LEN);
    debug_assert_eq!(dst_qs.len(), src.len());
    for ((chunk, q_blk), d_slot) in src
        .as_chunks::<Q8_BLOCK_LEN>()
        .0
        .iter()
        .zip(dst_qs.as_chunks_mut::<Q8_BLOCK_LEN>().0.iter_mut())
        .zip(dst_scales.iter_mut())
    {
        let mut max_abs = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs <= 1e-30 {
            *d_slot = 0.0;
            q_blk.fill(0);
        } else {
            let d = max_abs / 127.0;
            let inv_d = 127.0 / max_abs;
            *d_slot = d;
            for (q_dst, &v) in q_blk.iter_mut().zip(chunk.iter()) {
                *q_dst = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_act_row_avx2(src: &[f32], dst_qs: &mut [i8], dst_scales: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = dst_scales.len();
    debug_assert_eq!(src.len(), nb * Q8_BLOCK_LEN);
    debug_assert_eq!(dst_qs.len(), nb * Q8_BLOCK_LEN);
    let sign_mask = _mm256_set1_ps(-0.0);
    let min_i8 = _mm_set1_epi8(-127);

    for b in 0..nb {
        let sp = unsafe { src.as_ptr().add(b * Q8_BLOCK_LEN) };
        let qp = unsafe { dst_qs.as_mut_ptr().add(b * Q8_BLOCK_LEN) };
        let v0 = unsafe { _mm256_loadu_ps(sp) };
        let v1 = unsafe { _mm256_loadu_ps(sp.add(8)) };
        let v2 = unsafe { _mm256_loadu_ps(sp.add(16)) };
        let v3 = unsafe { _mm256_loadu_ps(sp.add(24)) };

        let m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        let m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        let m = _mm256_max_ps(m01, m23);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let max_abs = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));

        if max_abs <= 1e-30 {
            unsafe {
                *dst_scales.get_unchecked_mut(b) = 0.0;
                _mm256_storeu_si256(qp as *mut __m256i, _mm256_setzero_si256());
            }
        } else {
            let d = max_abs / 127.0;
            let vinv = _mm256_set1_ps(127.0 / max_abs);
            unsafe { *dst_scales.get_unchecked_mut(b) = d };

            let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
            let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
            let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv));
            let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv));

            let p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256::<1>(i0));
            let p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256::<1>(i1));
            let b_lo = _mm_max_epi8(_mm_packs_epi16(p01, p23), min_i8);

            let p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256::<1>(i2));
            let p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256::<1>(i3));
            let b_hi = _mm_max_epi8(_mm_packs_epi16(p45, p67), min_i8);

            unsafe {
                _mm_storeu_si128(qp as *mut __m128i, b_lo);
                _mm_storeu_si128(qp.add(16) as *mut __m128i, b_hi);
            }
        }
    }
}

#[inline]
fn quantize_act_row(src: &[f32], dst_qs: &mut [i8], dst_scales: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { quantize_act_row_avx2(src, dst_qs, dst_scales) };
            return;
        }
    }
    quantize_act_row_scalar(src, dst_qs, dst_scales);
}

/// Row-major `Q8_0` matrix (`rows × cols`, `cols % 32 == 0`) with separated `f32` scales
/// and contiguous 32-byte `i8` blocks.
pub(crate) struct Q8Matrix {
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
    scales: Vec<f32>,
    quants: Vec<i8>,
}

impl Q8Matrix {
    fn from_q8_0_raw(rows: usize, cols: usize, raw: &[u8]) -> Result<Self, NeuralError> {
        if !cols.is_multiple_of(Q8_BLOCK_LEN) {
            return Err(NeuralError::InvalidGguf("matrix cols not divisible by 32"));
        }
        let blocks_per_row = cols / Q8_BLOCK_LEN;
        let total_blocks = rows
            .checked_mul(blocks_per_row)
            .ok_or(NeuralError::InvalidGguf("matrix block count overflow"))?;
        let expected_bytes = total_blocks
            .checked_mul(34)
            .ok_or(NeuralError::InvalidGguf("matrix byte size overflow"))?;
        if raw.len() != expected_bytes {
            return Err(NeuralError::InvalidGguf("Q8_0 tensor byte length mismatch"));
        }
        let mut scales = Vec::with_capacity(total_blocks);
        let mut quants = vec![0i8; total_blocks * Q8_BLOCK_LEN];
        for (b_idx, chunk) in raw.as_chunks::<34>().0.iter().enumerate() {
            let d_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            scales.push(f16_to_f32(d_bits));
            let q_dst = &mut quants[b_idx * Q8_BLOCK_LEN..(b_idx + 1) * Q8_BLOCK_LEN];
            for (dst_q, &src_b) in q_dst.iter_mut().zip(&chunk[2..2 + Q8_BLOCK_LEN]) {
                *dst_q = src_b as i8;
            }
        }
        Ok(Self {
            rows,
            cols,
            blocks_per_row,
            scales,
            quants,
        })
    }

    fn from_f32_blocks<F>(
        rows: usize,
        cols: usize,
        mut fill_row: F,
    ) -> Result<Self, NeuralError>
    where
        F: FnMut(usize, &mut [f32]) -> Result<(), NeuralError>,
    {
        if !cols.is_multiple_of(Q8_BLOCK_LEN) {
            return Err(NeuralError::InvalidGguf("matrix cols not divisible by 32"));
        }
        let blocks_per_row = cols / Q8_BLOCK_LEN;
        let total_blocks = rows
            .checked_mul(blocks_per_row)
            .ok_or(NeuralError::InvalidGguf("matrix block count overflow"))?;
        let total_quants = total_blocks
            .checked_mul(Q8_BLOCK_LEN)
            .ok_or(NeuralError::InvalidGguf("matrix quant length overflow"))?;
        let mut scales = Vec::with_capacity(total_blocks);
        let mut quants = vec![0i8; total_quants];
        let mut row_buf = vec![0.0f32; cols];

        for r in 0..rows {
            fill_row(r, &mut row_buf)?;
            for (b_in_r, chunk) in row_buf.as_chunks::<Q8_BLOCK_LEN>().0.iter().enumerate() {
                let mut max_abs = 0.0f32;
                for &v in chunk {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let g_blk = r * blocks_per_row + b_in_r;
                let q_dst = &mut quants[g_blk * Q8_BLOCK_LEN..(g_blk + 1) * Q8_BLOCK_LEN];
                if max_abs <= 1e-30 {
                    scales.push(0.0);
                    q_dst.fill(0);
                } else {
                    let d = max_abs / 127.0;
                    let inv_d = 127.0 / max_abs;
                    scales.push(d);
                    for (dst_q, &v) in q_dst.iter_mut().zip(chunk.iter()) {
                        *dst_q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
        Ok(Self {
            rows,
            cols,
            blocks_per_row,
            scales,
            quants,
        })
    }

    #[inline]
    fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.cols);
        let b_base = row * self.blocks_per_row;
        let q_base = b_base * Q8_BLOCK_LEN;
        for b in 0..self.blocks_per_row {
            let d = self.scales[b_base + b];
            let qs = &self.quants[q_base + b * Q8_BLOCK_LEN..q_base + (b + 1) * Q8_BLOCK_LEN];
            let out = &mut dst[b * Q8_BLOCK_LEN..(b + 1) * Q8_BLOCK_LEN];
            for i in 0..Q8_BLOCK_LEN {
                out[i] = (qs[i] as f32) * d;
            }
        }
    }

    /// Computes `out[b * rows + r] = dot(W[r, :], X[b, :])` for `b in 0..batch`,
    /// streaming `W` once through cache while holding `X` in L1/L2.
    #[inline]
    pub(crate) fn matvec_batch(
        &self,
        x_qs: &[i8],
        x_scales: &[f32],
        batch: usize,
        out: &mut [f32],
    ) {
        if batch == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                if is_x86_feature_detected!("avxvnni") {
                    unsafe { self.matvec_batch_vnni(x_qs, x_scales, batch, out) };
                } else {
                    unsafe { self.matvec_batch_avx2(x_qs, x_scales, batch, out) };
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { self.matvec_batch_neon(x_qs, x_scales, batch, out) };
            return;
        }
        #[allow(unreachable_code)]
        self.matvec_batch_scalar(x_qs, x_scales, batch, out);
    }

    pub(crate) fn matvec_batch_scalar(
        &self,
        x_qs: &[i8],
        x_scales: &[f32],
        batch: usize,
        out: &mut [f32],
    ) {
        let nb = self.blocks_per_row;
        let cols = nb * Q8_BLOCK_LEN;
        let rows = self.rows;
        assert!(x_qs.len() >= batch * cols && x_scales.len() >= batch * nb && out.len() >= batch * rows);
        for r in 0..rows {
            let s_row = &self.scales[r * nb..(r + 1) * nb];
            let q_row = &self.quants[r * cols..(r + 1) * cols];
            for b in 0..batch {
                let xq_b = &x_qs[b * cols..(b + 1) * cols];
                let xd_b = &x_scales[b * nb..(b + 1) * nb];
                let mut sum = 0.0f32;
                for k in 0..nb {
                    let dw = s_row[k];
                    let dx = xd_b[k];
                    if dw == 0.0 || dx == 0.0 {
                        continue;
                    }
                    let qw = &q_row[k * Q8_BLOCK_LEN..(k + 1) * Q8_BLOCK_LEN];
                    let qx = &xq_b[k * Q8_BLOCK_LEN..(k + 1) * Q8_BLOCK_LEN];
                    let mut isum = 0i32;
                    for i in 0..Q8_BLOCK_LEN {
                        isum += (qw[i] as i32) * (qx[i] as i32);
                    }
                    sum += (dw * dx) * (isum as f32);
                }
                out[b * rows + r] = sum;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn matvec_batch_avx2(
        &self,
        x_qs: &[i8],
        x_scales: &[f32],
        batch: usize,
        out: &mut [f32],
    ) {
        use std::arch::x86_64::*;

        let nb = self.blocks_per_row;
        let cols = nb * Q8_BLOCK_LEN;
        let rows = self.rows;
        if batch == 0 || rows == 0 {
            return;
        }
        assert!(
            x_qs.len() >= batch * cols
                && x_scales.len() >= batch * nb
                && out.len() >= batch * rows
                && self.scales.len() >= rows * nb
                && self.quants.len() >= rows * cols
        );

        let ones16 = _mm256_set1_epi16(1);

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn hsum256_ps(v: __m256) -> f32 {
            use std::arch::x86_64::*;
            // Match `_mm256_hadd_ps` binary reduction order `((x0+x1)+(x2+x3)) + ((x4+x5)+(x6+x7))`
            // so odd-batch / tail rows stay bit-for-bit identical (`f32::to_bits`) to 4-row / 2x2 tiles.
            let h1 = _mm256_hadd_ps(v, v);
            let h2 = _mm256_hadd_ps(h1, h1);
            let s = _mm_add_ss(_mm256_castps256_ps128(h2), _mm256_extractf128_ps(h2, 1));
            _mm_cvtss_f32(s)
        }

        // Zero-spill, zero-bounds-check AVX2+FMA kernels (`<= 12` YMM regs out of 16):
        // - `batch == 1`: `4-row × 1-batch` (`9` YMM regs, contiguous 16-byte `_mm_storeu_ps`).
        // - `batch >= 2`: `2-row × 2-batch` (`4` accumulators, peak `12` YMM regs, zero stack
        //   spills, 2x weight & activation reuse, contiguous 8-byte `_mm_storel_pd` stores).
        let w_s = self.scales.as_ptr();
        let w_q = self.quants.as_ptr();
        let xq_base = x_qs.as_ptr();
        let xd_base = x_scales.as_ptr();
        let out_base = out.as_mut_ptr();

        if batch == 1 {
            let mut r = 0usize;
            while r + 4 <= rows {
                let s0 = unsafe { w_s.add(r * nb) };
                let s1 = unsafe { w_s.add((r + 1) * nb) };
                let s2 = unsafe { w_s.add((r + 2) * nb) };
                let s3 = unsafe { w_s.add((r + 3) * nb) };
                let q0 = unsafe { w_q.add(r * cols) };
                let q1 = unsafe { w_q.add((r + 1) * cols) };
                let q2 = unsafe { w_q.add((r + 2) * cols) };
                let q3 = unsafe { w_q.add((r + 3) * cols) };
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                for k in 0..nb {
                    let dx = unsafe { *xd_base.add(k) };
                    let off = k * Q8_BLOCK_LEN;
                    let vx = unsafe { _mm256_loadu_si256(xq_base.add(off) as *const __m256i) };

                    let vw0 = unsafe { _mm256_loadu_si256(q0.add(off) as *const __m256i) };
                    let p0 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0)),
                        ones16,
                    );
                    acc0 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(p0),
                        _mm256_set1_ps(unsafe { *s0.add(k) } * dx),
                        acc0,
                    );

                    let vw1 = unsafe { _mm256_loadu_si256(q1.add(off) as *const __m256i) };
                    let p1 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(vw1), _mm256_sign_epi8(vx, vw1)),
                        ones16,
                    );
                    acc1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(p1),
                        _mm256_set1_ps(unsafe { *s1.add(k) } * dx),
                        acc1,
                    );

                    let vw2 = unsafe { _mm256_loadu_si256(q2.add(off) as *const __m256i) };
                    let p2 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(vw2), _mm256_sign_epi8(vx, vw2)),
                        ones16,
                    );
                    acc2 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(p2),
                        _mm256_set1_ps(unsafe { *s2.add(k) } * dx),
                        acc2,
                    );

                    let vw3 = unsafe { _mm256_loadu_si256(q3.add(off) as *const __m256i) };
                    let p3 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(vw3), _mm256_sign_epi8(vx, vw3)),
                        ones16,
                    );
                    acc3 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(p3),
                        _mm256_set1_ps(unsafe { *s3.add(k) } * dx),
                        acc3,
                    );
                }
                let h0123 = _mm256_hadd_ps(_mm256_hadd_ps(acc0, acc1), _mm256_hadd_ps(acc2, acc3));
                let sum128 = _mm_add_ps(
                    _mm256_castps256_ps128(h0123),
                    _mm256_extractf128_ps(h0123, 1),
                );
                unsafe { _mm_storeu_ps(out_base.add(r), sum128) };
                r += 4;
            }
            while r < rows {
                let s_ptr = unsafe { w_s.add(r * nb) };
                let q_ptr = unsafe { w_q.add(r * cols) };
                let mut acc = _mm256_setzero_ps();
                for k in 0..nb {
                    let off = k * Q8_BLOCK_LEN;
                    let scale = unsafe { *s_ptr.add(k) * *xd_base.add(k) };
                    let vw = unsafe { _mm256_loadu_si256(q_ptr.add(off) as *const __m256i) };
                    let vx = unsafe { _mm256_loadu_si256(xq_base.add(off) as *const __m256i) };
                    let p = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(vw), _mm256_sign_epi8(vx, vw)),
                        ones16,
                    );
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
                }
                unsafe { *out_base.add(r) = hsum256_ps(acc) };
                r += 1;
            }
            return;
        }

        let mut r = 0usize;
        while r + 2 <= rows {
            let s0 = unsafe { w_s.add(r * nb) };
            let s1 = unsafe { w_s.add((r + 1) * nb) };
            let q0 = unsafe { w_q.add(r * cols) };
            let q1 = unsafe { w_q.add((r + 1) * cols) };

            let mut b0 = 0usize;
            while b0 + 2 <= batch {
                let xq0 = unsafe { xq_base.add(b0 * cols) };
                let xq1 = unsafe { xq_base.add((b0 + 1) * cols) };
                let xd0 = unsafe { xd_base.add(b0 * nb) };
                let xd1 = unsafe { xd_base.add((b0 + 1) * nb) };

                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();

                for k in 0..nb {
                    let off = k * Q8_BLOCK_LEN;
                    let vx0 = unsafe { _mm256_loadu_si256(xq0.add(off) as *const __m256i) };
                    let vx1 = unsafe { _mm256_loadu_si256(xq1.add(off) as *const __m256i) };
                    let dx0 = unsafe { *xd0.add(k) };
                    let dx1 = unsafe { *xd1.add(k) };

                    let dw0 = unsafe { *s0.add(k) };
                    let vw0 = unsafe { _mm256_loadu_si256(q0.add(off) as *const __m256i) };
                    let aw0 = _mm256_abs_epi8(vw0);
                    let p00 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(vx0, vw0)), ones16);
                    a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00), _mm256_set1_ps(dw0 * dx0), a00);
                    let p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(vx1, vw0)), ones16);
                    a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01), _mm256_set1_ps(dw0 * dx1), a01);

                    let dw1 = unsafe { *s1.add(k) };
                    let vw1 = unsafe { _mm256_loadu_si256(q1.add(off) as *const __m256i) };
                    let aw1 = _mm256_abs_epi8(vw1);
                    let p10 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(vx0, vw1)), ones16);
                    a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10), _mm256_set1_ps(dw1 * dx0), a10);
                    let p11 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(vx1, vw1)), ones16);
                    a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11), _mm256_set1_ps(dw1 * dx1), a11);
                }

                let h = _mm256_hadd_ps(_mm256_hadd_ps(a00, a10), _mm256_hadd_ps(a01, a11));
                let s4 = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
                let d4 = _mm_castps_pd(s4);
                unsafe {
                    _mm_storel_pd(out_base.add(b0 * rows + r) as *mut f64, d4);
                    _mm_storeh_pd(out_base.add((b0 + 1) * rows + r) as *mut f64, d4);
                }
                b0 += 2;
            }

            if b0 < batch {
                let xq_b = unsafe { xq_base.add(b0 * cols) };
                let xd_b = unsafe { xd_base.add(b0 * nb) };
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                for k in 0..nb {
                    let off = k * Q8_BLOCK_LEN;
                    let dx = unsafe { *xd_b.add(k) };
                    let vx = unsafe { _mm256_loadu_si256(xq_b.add(off) as *const __m256i) };

                    let vw0 = unsafe { _mm256_loadu_si256(q0.add(off) as *const __m256i) };
                    let p0 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0)),
                        ones16,
                    );
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(unsafe { *s0.add(k) } * dx), a0);

                    let vw1 = unsafe { _mm256_loadu_si256(q1.add(off) as *const __m256i) };
                    let p1 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(vw1), _mm256_sign_epi8(vx, vw1)),
                        ones16,
                    );
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(unsafe { *s1.add(k) } * dx), a1);
                }
                unsafe {
                    *out_base.add(b0 * rows + r) = hsum256_ps(a0);
                    *out_base.add(b0 * rows + r + 1) = hsum256_ps(a1);
                }
            }
            r += 2;
        }

        if r < rows {
            let s_ptr = unsafe { w_s.add(r * nb) };
            let q_ptr = unsafe { w_q.add(r * cols) };
            for b in 0..batch {
                let xq_b = unsafe { xq_base.add(b * cols) };
                let xd_b = unsafe { xd_base.add(b * nb) };
                let mut acc = _mm256_setzero_ps();
                for k in 0..nb {
                    let off = k * Q8_BLOCK_LEN;
                    let scale = unsafe { *s_ptr.add(k) * *xd_b.add(k) };
                    let vw = unsafe { _mm256_loadu_si256(q_ptr.add(off) as *const __m256i) };
                    let vx = unsafe { _mm256_loadu_si256(xq_b.add(off) as *const __m256i) };
                    let p = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(vw), _mm256_sign_epi8(vx, vw)),
                        ones16,
                    );
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
                }
                unsafe { *out_base.add(b * rows + r) = hsum256_ps(acc) };
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    unsafe fn matvec_batch_vnni(
        &self,
        x_qs: &[i8],
        x_scales: &[f32],
        batch: usize,
        out: &mut [f32],
    ) {
        use std::arch::x86_64::*;

        let nb = self.blocks_per_row;
        let cols = nb * Q8_BLOCK_LEN;
        let rows = self.rows;
        if batch == 0 || rows == 0 {
            return;
        }
        assert!(
            x_qs.len() >= batch * cols
                && x_scales.len() >= batch * nb
                && out.len() >= batch * rows
                && self.scales.len() >= rows * nb
                && self.quants.len() >= rows * cols
        );

        let zero = _mm256_setzero_si256();
        let w_s = self.scales.as_ptr();
        let w_q = self.quants.as_ptr();
        let xq_base = x_qs.as_ptr();
        let xd_base = x_scales.as_ptr();
        let out_base = out.as_mut_ptr();

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn hsum256_ps(v: __m256) -> f32 {
            use std::arch::x86_64::*;
            let h1 = _mm256_hadd_ps(v, v);
            let h2 = _mm256_hadd_ps(h1, h1);
            let s = _mm_add_ss(_mm256_castps256_ps128(h2), _mm256_extractf128_ps(h2, 1));
            _mm_cvtss_f32(s)
        }

        if batch == 1 {
            let mut r = 0usize;
            while r + 4 <= rows {
                let s0 = unsafe { w_s.add(r * nb) };
                let s1 = unsafe { w_s.add((r + 1) * nb) };
                let s2 = unsafe { w_s.add((r + 2) * nb) };
                let s3 = unsafe { w_s.add((r + 3) * nb) };
                let q0 = unsafe { w_q.add(r * cols) };
                let q1 = unsafe { w_q.add((r + 1) * cols) };
                let q2 = unsafe { w_q.add((r + 2) * cols) };
                let q3 = unsafe { w_q.add((r + 3) * cols) };
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                for k in 0..nb {
                    let dx = unsafe { *xd_base.add(k) };
                    let off = k * Q8_BLOCK_LEN;
                    let vx = unsafe { _mm256_loadu_si256(xq_base.add(off) as *const __m256i) };

                    let vw0 = unsafe { _mm256_loadu_si256(q0.add(off) as *const __m256i) };
                    let p0 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0));
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(unsafe { *s0.add(k) } * dx), acc0);

                    let vw1 = unsafe { _mm256_loadu_si256(q1.add(off) as *const __m256i) };
                    let p1 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw1), _mm256_sign_epi8(vx, vw1));
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(unsafe { *s1.add(k) } * dx), acc1);

                    let vw2 = unsafe { _mm256_loadu_si256(q2.add(off) as *const __m256i) };
                    let p2 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw2), _mm256_sign_epi8(vx, vw2));
                    acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(unsafe { *s2.add(k) } * dx), acc2);

                    let vw3 = unsafe { _mm256_loadu_si256(q3.add(off) as *const __m256i) };
                    let p3 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw3), _mm256_sign_epi8(vx, vw3));
                    acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(unsafe { *s3.add(k) } * dx), acc3);
                }
                let h0123 = _mm256_hadd_ps(_mm256_hadd_ps(acc0, acc1), _mm256_hadd_ps(acc2, acc3));
                let sum128 = _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1));
                unsafe { _mm_storeu_ps(out_base.add(r), sum128) };
                r += 4;
            }
            while r < rows {
                let s_ptr = unsafe { w_s.add(r * nb) };
                let q_ptr = unsafe { w_q.add(r * cols) };
                let mut acc = _mm256_setzero_ps();
                for k in 0..nb {
                    let off = k * Q8_BLOCK_LEN;
                    let scale = unsafe { *s_ptr.add(k) * *xd_base.add(k) };
                    let vw = unsafe { _mm256_loadu_si256(q_ptr.add(off) as *const __m256i) };
                    let vx = unsafe { _mm256_loadu_si256(xq_base.add(off) as *const __m256i) };
                    let p = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw), _mm256_sign_epi8(vx, vw));
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
                }
                unsafe { *out_base.add(r) = hsum256_ps(acc) };
                r += 1;
            }
            return;
        }

        let mut r = 0usize;
        while r + 2 <= rows {
            let s0 = unsafe { w_s.add(r * nb) };
            let s1 = unsafe { w_s.add((r + 1) * nb) };
            let q0 = unsafe { w_q.add(r * cols) };
            let q1 = unsafe { w_q.add((r + 1) * cols) };

            let mut b0 = 0usize;
            while b0 + 2 <= batch {
                let xq0 = unsafe { xq_base.add(b0 * cols) };
                let xq1 = unsafe { xq_base.add((b0 + 1) * cols) };
                let xd0 = unsafe { xd_base.add(b0 * nb) };
                let xd1 = unsafe { xd_base.add((b0 + 1) * nb) };

                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();

                for k in 0..nb {
                    let off = k * Q8_BLOCK_LEN;
                    let vx0 = unsafe { _mm256_loadu_si256(xq0.add(off) as *const __m256i) };
                    let vx1 = unsafe { _mm256_loadu_si256(xq1.add(off) as *const __m256i) };
                    let dx0 = unsafe { *xd0.add(k) };
                    let dx1 = unsafe { *xd1.add(k) };

                    let dw0 = unsafe { *s0.add(k) };
                    let vw0 = unsafe { _mm256_loadu_si256(q0.add(off) as *const __m256i) };
                    let aw0 = _mm256_abs_epi8(vw0);
                    let p00 = _mm256_dpbusd_avx_epi32(zero, aw0, _mm256_sign_epi8(vx0, vw0));
                    a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00), _mm256_set1_ps(dw0 * dx0), a00);
                    let p01 = _mm256_dpbusd_avx_epi32(zero, aw0, _mm256_sign_epi8(vx1, vw0));
                    a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01), _mm256_set1_ps(dw0 * dx1), a01);

                    let dw1 = unsafe { *s1.add(k) };
                    let vw1 = unsafe { _mm256_loadu_si256(q1.add(off) as *const __m256i) };
                    let aw1 = _mm256_abs_epi8(vw1);
                    let p10 = _mm256_dpbusd_avx_epi32(zero, aw1, _mm256_sign_epi8(vx0, vw1));
                    a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10), _mm256_set1_ps(dw1 * dx0), a10);
                    let p11 = _mm256_dpbusd_avx_epi32(zero, aw1, _mm256_sign_epi8(vx1, vw1));
                    a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11), _mm256_set1_ps(dw1 * dx1), a11);
                }

                let h = _mm256_hadd_ps(_mm256_hadd_ps(a00, a10), _mm256_hadd_ps(a01, a11));
                let s4 = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
                let d4 = _mm_castps_pd(s4);
                unsafe {
                    _mm_storel_pd(out_base.add(b0 * rows + r) as *mut f64, d4);
                    _mm_storeh_pd(out_base.add((b0 + 1) * rows + r) as *mut f64, d4);
                }
                b0 += 2;
            }

            if b0 < batch {
                let xq_b = unsafe { xq_base.add(b0 * cols) };
                let xd_b = unsafe { xd_base.add(b0 * nb) };
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                for k in 0..nb {
                    let off = k * Q8_BLOCK_LEN;
                    let dx = unsafe { *xd_b.add(k) };
                    let vx = unsafe { _mm256_loadu_si256(xq_b.add(off) as *const __m256i) };

                    let vw0 = unsafe { _mm256_loadu_si256(q0.add(off) as *const __m256i) };
                    let p0 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0));
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(unsafe { *s0.add(k) } * dx), a0);

                    let vw1 = unsafe { _mm256_loadu_si256(q1.add(off) as *const __m256i) };
                    let p1 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw1), _mm256_sign_epi8(vx, vw1));
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(unsafe { *s1.add(k) } * dx), a1);
                }
                unsafe {
                    *out_base.add(b0 * rows + r) = hsum256_ps(a0);
                    *out_base.add(b0 * rows + r + 1) = hsum256_ps(a1);
                }
            }
            r += 2;
        }

        if r < rows {
            let s_ptr = unsafe { w_s.add(r * nb) };
            let q_ptr = unsafe { w_q.add(r * cols) };
            for b in 0..batch {
                let xq_b = unsafe { xq_base.add(b * cols) };
                let xd_b = unsafe { xd_base.add(b * nb) };
                let mut acc = _mm256_setzero_ps();
                for k in 0..nb {
                    let off = k * Q8_BLOCK_LEN;
                    let scale = unsafe { *s_ptr.add(k) * *xd_b.add(k) };
                    let vw = unsafe { _mm256_loadu_si256(q_ptr.add(off) as *const __m256i) };
                    let vx = unsafe { _mm256_loadu_si256(xq_b.add(off) as *const __m256i) };
                    let p = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw), _mm256_sign_epi8(vx, vw));
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
                }
                unsafe { *out_base.add(b * rows + r) = hsum256_ps(acc) };
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn matvec_batch_neon(
        &self,
        x_qs: &[i8],
        x_scales: &[f32],
        batch: usize,
        out: &mut [f32],
    ) {
        use std::arch::aarch64::*;

        let nb = self.blocks_per_row;
        let cols = nb * Q8_BLOCK_LEN;
        let rows = self.rows;
        assert!(x_qs.len() >= batch * cols && x_scales.len() >= batch * nb && out.len() >= batch * rows);
        for r in 0..rows {
            let s_ptr = unsafe { self.scales.as_ptr().add(r * nb) };
            let q_ptr = unsafe { self.quants.as_ptr().add(r * cols) };
            for b in 0..batch {
                let xq_b = unsafe { x_qs.as_ptr().add(b * cols) };
                let xd_b = unsafe { x_scales.as_ptr().add(b * nb) };
                let mut sum = 0.0f32;
                for k in 0..nb {
                    let scale = unsafe { *s_ptr.add(k) * *xd_b.add(k) };
                    let wp = unsafe { q_ptr.add(k * Q8_BLOCK_LEN) };
                    let xp = unsafe { xq_b.add(k * Q8_BLOCK_LEN) };
                    let w0 = unsafe { vld1q_s8(wp) };
                    let w1 = unsafe { vld1q_s8(wp.add(16)) };
                    let x0 = unsafe { vld1q_s8(xp) };
                    let x1 = unsafe { vld1q_s8(xp.add(16)) };

                    let m0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                    let m1 = vmull_high_s8(w0, x0);
                    let m2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                    let m3 = vmull_high_s8(w1, x1);

                    let s01 = vaddq_s16(m0, m1);
                    let s23 = vaddq_s16(m2, m3);
                    let isum = vaddlvq_s16(s01) + vaddlvq_s16(s23);
                    sum += scale * (isum as f32);
                }
                out[b * rows + r] = sum;
            }
        }
    }
}

struct Qwen3Layer {
    attn_norm: Vec<f32>,
    attn_q: Q8Matrix,
    attn_k: Q8Matrix,
    attn_v: Q8Matrix,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_output: Q8Matrix,
    ffn_norm: Vec<f32>,
    ffn_gate: Q8Matrix,
    ffn_up: Q8Matrix,
    ffn_down: Q8Matrix,
}

/// Immutable, thread-safe (`Send + Sync`) `Mei-15M` (`Qwen3`) language model.
pub struct NeuralLm {
    model_id: u64,
    n_vocab: usize,
    n_layers: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    max_pos: usize,
    rms_eps: f32,
    bos_id: u16,
    eos_id: u16,
    pad_id: u16,
    /// `O(1)` BMP codepoint -> token ID table (`0xFFFF` = fall back to UTF-8 bytes).
    bmp_to_id: Box<[u16; 65536]>,
    byte_to_id: [u16; 256],
    /// Precomputed RoPE `(cos, sin)` tables (`[max_pos * (head_dim / 2)]`).
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    token_embd: Q8Matrix,
    output_weight: Option<Q8Matrix>,
    output_norm: Vec<f32>,
    layers: Vec<Qwen3Layer>,
    /// Precomputed `<BOS>` (`pos = 0`) KV state (`[n_layers * (n_head_kv * head_dim)]`) and
    /// `[n_vocab]` log-probabilities so every decode starts with `0` `<BOS>` forward cost.
    bos_k: Vec<f32>,
    bos_v: Vec<f32>,
    bos_log_probs: Vec<f32>,
}

impl NeuralLm {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, NeuralError> {
        let file = File::open(path.as_ref())?;
        // SAFETY: read-only mapping parsed and copied into aligned `Q8Matrix` storage before return.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_bytes(&mmap)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NeuralError> {
        let parsed = parse_gguf(bytes)?;
        let arch = parsed
            .get_str("general.architecture")
            .ok_or(NeuralError::MissingMetadata("general.architecture"))?;
        if arch != "qwen3" {
            return Err(NeuralError::UnsupportedArch(arch.to_string()));
        }

        let n_layers = parsed
            .get_u32("qwen3.block_count")
            .ok_or(NeuralError::MissingMetadata("qwen3.block_count"))? as usize;
        let n_embd = parsed
            .get_u32("qwen3.embedding_length")
            .ok_or(NeuralError::MissingMetadata("qwen3.embedding_length"))? as usize;
        let n_ff = parsed
            .get_u32("qwen3.feed_forward_length")
            .ok_or(NeuralError::MissingMetadata("qwen3.feed_forward_length"))? as usize;
        let n_head = parsed
            .get_u32("qwen3.attention.head_count")
            .ok_or(NeuralError::MissingMetadata("qwen3.attention.head_count"))? as usize;
        let n_head_kv = parsed
            .get_u32("qwen3.attention.head_count_kv")
            .ok_or(NeuralError::MissingMetadata("qwen3.attention.head_count_kv"))?
            as usize;
        let max_pos = parsed
            .get_u32("qwen3.context_length")
            .unwrap_or(512)
            .clamp(64, 2048) as usize;
        let head_dim = parsed
            .get_u32("qwen3.attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| n_embd / n_head.max(1));
        let rope_base = parsed.get_f32("qwen3.rope.freq_base").unwrap_or(10_000.0);
        let rms_eps = parsed
            .get_f32("qwen3.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);

        if n_layers == 0
            || n_layers > 64
            || n_embd == 0
            || n_embd > 4096
            || n_ff == 0
            || n_ff > 16384
            || n_head == 0
            || n_head > 64
            || n_head_kv == 0
            || n_head_kv > 64
            || !n_head.is_multiple_of(n_head_kv)
            || n_head.checked_mul(head_dim) != Some(n_embd)
            || !head_dim.is_multiple_of(2)
            || !n_embd.is_multiple_of(Q8_BLOCK_LEN)
            || !n_ff.is_multiple_of(Q8_BLOCK_LEN)
        {
            return Err(NeuralError::InvalidGguf(
                "invalid Qwen3 layer/head/block alignment dimensions",
            ));
        }
        let kv_dim = n_head_kv * head_dim;
        if !kv_dim.is_multiple_of(Q8_BLOCK_LEN) {
            return Err(NeuralError::InvalidGguf("kv_dim must be divisible by 32"));
        }

        let tokens = parsed
            .tokens
            .as_ref()
            .ok_or(NeuralError::MissingMetadata("tokenizer.ggml.tokens"))?;
        let n_vocab = tokens.len();
        if n_vocab == 0 || n_vocab > u16::MAX as usize {
            return Err(NeuralError::InvalidGguf("vocab_size out of u16 range"));
        }
        let bos_id = parsed.get_u32("tokenizer.ggml.bos_token_id").unwrap_or(1) as u16;
        let eos_id = parsed.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(2) as u16;
        let pad_id = parsed
            .get_u32("tokenizer.ggml.padding_token_id")
            .unwrap_or(3) as u16;
        if usize::from(bos_id) >= n_vocab || usize::from(eos_id) >= n_vocab {
            return Err(NeuralError::InvalidGguf("bos/eos token id out of range"));
        }

        let mut bmp_to_id = Box::new([0xFFFFu16; 65536]);
        let mut byte_to_id = [0u16; 256];
        let mut byte_seen = [false; 256];
        let token_types = parsed.token_types.as_deref();

        for (tid, piece) in tokens.iter().enumerate() {
            let ttype = token_types.and_then(|ts| ts.get(tid).copied()).unwrap_or(1);
            // Skip unknown (2) and control (3) tokens.
            if ttype == 2 || ttype == 3 {
                continue;
            }
            if piece.len() == 6
                && piece.starts_with("<0x")
                && piece.ends_with('>')
                && let Ok(b) = u8::from_str_radix(&piece[3..5], 16)
            {
                byte_to_id[usize::from(b)] = tid as u16;
                byte_seen[usize::from(b)] = true;
                continue;
            }
            if piece == "\u{2581}" {
                if bmp_to_id[' ' as usize] == 0xFFFF {
                    bmp_to_id[' ' as usize] = tid as u16;
                }
                if bmp_to_id[0x2581] == 0xFFFF {
                    bmp_to_id[0x2581] = tid as u16;
                }
                continue;
            }
            let mut chars = piece.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                let cp = ch as u32;
                if cp <= 0xFFFF && bmp_to_id[cp as usize] == 0xFFFF {
                    bmp_to_id[cp as usize] = tid as u16;
                }
            }
        }
        if !byte_seen.iter().all(|&ok| ok) {
            return Err(NeuralError::InvalidGguf(
                "tokenizer missing <0x00>..<0xFF> byte fallback tokens",
            ));
        }

        let half_hd = head_dim / 2;
        let mut rope_cos = vec![0.0f32; max_pos * half_hd];
        let mut rope_sin = vec![0.0f32; max_pos * half_hd];
        for pos in 0..max_pos {
            for i in 0..half_hd {
                let freq = 1.0f32 / rope_base.powf((2 * i) as f32 / head_dim as f32);
                let angle = (pos as f32) * freq;
                rope_cos[pos * half_hd + i] = angle.cos();
                rope_sin[pos * half_hd + i] = angle.sin();
            }
        }

        let token_embd = parsed.load_q8_matrix(bytes, "token_embd.weight", n_vocab, n_embd)?;
        let output_weight = if parsed.tensors.contains_key("output.weight") {
            Some(parsed.load_q8_matrix(bytes, "output.weight", n_vocab, n_embd)?)
        } else {
            None
        };
        let output_norm = parsed.load_f32_vec(bytes, "output_norm.weight", n_embd)?;
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(Qwen3Layer {
                attn_norm: parsed.load_f32_vec(bytes, &format!("blk.{l}.attn_norm.weight"), n_embd)?,
                attn_q: parsed.load_q8_matrix(bytes, &format!("blk.{l}.attn_q.weight"), n_embd, n_embd)?,
                attn_k: parsed.load_q8_matrix(bytes, &format!("blk.{l}.attn_k.weight"), kv_dim, n_embd)?,
                attn_v: parsed.load_q8_matrix(bytes, &format!("blk.{l}.attn_v.weight"), kv_dim, n_embd)?,
                attn_q_norm: parsed.load_f32_vec(bytes, &format!("blk.{l}.attn_q_norm.weight"), head_dim)?,
                attn_k_norm: parsed.load_f32_vec(bytes, &format!("blk.{l}.attn_k_norm.weight"), head_dim)?,
                attn_output: parsed.load_q8_matrix(bytes, &format!("blk.{l}.attn_output.weight"), n_embd, n_embd)?,
                ffn_norm: parsed.load_f32_vec(bytes, &format!("blk.{l}.ffn_norm.weight"), n_embd)?,
                ffn_gate: parsed.load_q8_matrix(bytes, &format!("blk.{l}.ffn_gate.weight"), n_ff, n_embd)?,
                ffn_up: parsed.load_q8_matrix(bytes, &format!("blk.{l}.ffn_up.weight"), n_ff, n_embd)?,
                ffn_down: parsed.load_q8_matrix(bytes, &format!("blk.{l}.ffn_down.weight"), n_embd, n_ff)?,
            });
        }

        let mut model = Self {
            model_id: NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed),
            n_vocab,
            n_layers,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            max_pos,
            rms_eps,
            bos_id,
            eos_id,
            pad_id,
            bmp_to_id,
            byte_to_id,
            rope_cos,
            rope_sin,
            token_embd,
            output_weight,
            output_norm,
            layers,
            bos_k: vec![0.0; n_layers * kv_dim],
            bos_v: vec![0.0; n_layers * kv_dim],
            bos_log_probs: vec![0.0; n_vocab],
        };
        model.precompute_bos_state();
        Ok(model)
    }

    #[inline]
    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.n_vocab
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.n_layers
    }

    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.n_embd
    }

    #[inline]
    pub fn bos_id(&self) -> u16 {
        self.bos_id
    }

    #[inline]
    pub fn eos_id(&self) -> u16 {
        self.eos_id
    }

    #[inline]
    pub fn pad_id(&self) -> u16 {
        self.pad_id
    }

    /// Precomputed `<BOS>` (`pos = 0`) log-probability $\ln P(v \mid \texttt{<BOS>})$.
    #[inline]
    pub fn bos_log_prob(&self, tok: u16) -> f32 {
        self.bos_log_probs[usize::from(tok)]
    }

    /// If the first Unicode scalar of `text` maps directly to a single BMP character token,
    /// returns `Some(tok_id)` (`0` heap allocations; returns `None` for byte-fallback chars).
    #[inline]
    pub fn encode_first_bmp_char(&self, text: &str) -> Option<u16> {
        let ch = text.chars().next()?;
        let cp = ch as u32;
        if cp <= 0xFFFF {
            let tid = self.bmp_to_id[cp as usize];
            if tid != 0xFFFF {
                return Some(tid);
            }
        }
        None
    }

    /// Returns the very first token ID emitted by `encode_into(text)` (`0` heap allocations).
    #[inline]
    pub fn encode_first_token(&self, text: &str) -> Option<u16> {
        if text.is_empty() {
            return None;
        }
        if let Some(tid) = self.encode_first_bmp_char(text) {
            return Some(tid);
        }
        Some(self.byte_to_id[usize::from(text.as_bytes()[0])])
    }

    #[inline]
    fn lm_head(&self) -> &Q8Matrix {
        self.output_weight.as_ref().unwrap_or(&self.token_embd)
    }

    /// Encodes `text` into pure single-char BMP + byte-fallback token IDs (`0` heap allocations).
    #[inline]
    pub fn encode_into(&self, text: &str, out: &mut Vec<u16>) {
        out.reserve(text.len());
        for ch in text.chars() {
            let cp = ch as u32;
            if cp <= 0xFFFF {
                let tid = self.bmp_to_id[cp as usize];
                if tid != 0xFFFF {
                    out.push(tid);
                    continue;
                }
            }
            let mut buf = [0u8; 4];
            for &b in ch.encode_utf8(&mut buf).as_bytes() {
                out.push(self.byte_to_id[usize::from(b)]);
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u16> {
        let mut out = Vec::with_capacity(text.chars().count());
        self.encode_into(text, &mut out);
        out
    }

    /// Returns `Some(tid)` if and only if `encode_into(text)` yields exactly 1 token (`0` allocs).
    #[inline]
    pub fn encode_single_token(&self, text: &str) -> Option<u16> {
        if text.len() == 1 {
            let b = text.as_bytes()[0] as usize;
            let tid = self.bmp_to_id[b];
            return Some(if tid != 0xFFFF { tid } else { self.byte_to_id[b] });
        }
        let mut chars = text.chars();
        let ch = chars.next()?;
        if chars.next().is_some() {
            return None;
        }
        let cp = ch as u32;
        if cp <= 0xFFFF {
            let tid = self.bmp_to_id[cp as usize];
            if tid != 0xFFFF {
                return Some(tid);
            }
        }
        None
    }

    /// Strips any leading UTF-8 continuation byte-fallback tokens (`<0x80>..<0xBF>`) when a
    /// long token slice is truncated from the left, ensuring `<BOS>` always precedes a complete
    /// Unicode character boundary.
    #[inline]
    fn trim_leading_utf8_continuations<'a>(&self, mut toks: &'a [u16]) -> &'a [u16] {
        let cont_ids = &self.byte_to_id[0x80..=0xBF];
        while let Some(&first) = toks.first() {
            if cont_ids.contains(&first) {
                toks = &toks[1..];
            } else {
                break;
            }
        }
        toks
    }

    fn precompute_bos_state(&mut self) {
        let d = self.n_embd;
        let kv_dim = self.n_head_kv * self.head_dim;
        let ff = self.n_ff;
        let hd = self.head_dim;
        let half_hd = hd / 2;
        let d_blks = d / Q8_BLOCK_LEN;
        let ff_blks = ff / Q8_BLOCK_LEN;

        let mut h = vec![0.0f32; d];
        self.token_embd.dequant_row(usize::from(self.bos_id), &mut h);

        let mut xn = vec![0.0f32; d];
        let mut xq_qs = vec![0i8; d];
        let mut xq_sc = vec![0.0f32; d_blks];
        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_cat = vec![0.0f32; d];
        let mut proj = vec![0.0f32; d];
        let mut gate = vec![0.0f32; ff];
        let mut up = vec![0.0f32; ff];
        let mut fq_qs = vec![0i8; ff];
        let mut fq_sc = vec![0.0f32; ff_blks];

        let cos0 = &self.rope_cos[..half_hd];
        let sin0 = &self.rope_sin[..half_hd];

        for l in 0..self.n_layers {
            let layer = &self.layers[l];
            rmsnorm(&h, &layer.attn_norm, self.rms_eps, &mut xn);
            quantize_act_row(&xn, &mut xq_qs, &mut xq_sc);
            layer.attn_q.matvec_batch(&xq_qs, &xq_sc, 1, &mut q);
            layer.attn_k.matvec_batch(&xq_qs, &xq_sc, 1, &mut k);
            layer.attn_v.matvec_batch(&xq_qs, &xq_sc, 1, &mut v);

            for qh in 0..self.n_head {
                rmsnorm_in_place(&mut q[qh * hd..(qh + 1) * hd], &layer.attn_q_norm, self.rms_eps);
                apply_rope_in_place(&mut q[qh * hd..(qh + 1) * hd], cos0, sin0);
            }
            for kh in 0..self.n_head_kv {
                rmsnorm_in_place(&mut k[kh * hd..(kh + 1) * hd], &layer.attn_k_norm, self.rms_eps);
                apply_rope_in_place(&mut k[kh * hd..(kh + 1) * hd], cos0, sin0);
            }

            self.bos_k[l * kv_dim..(l + 1) * kv_dim].copy_from_slice(&k);
            self.bos_v[l * kv_dim..(l + 1) * kv_dim].copy_from_slice(&v);

            // At pos = 0 (<BOS> alone), softmax over 1 position has weight 1.0 on `v[kvh]`.
            let group = self.n_head / self.n_head_kv;
            for qh in 0..self.n_head {
                let kvh = qh / group;
                attn_cat[qh * hd..(qh + 1) * hd].copy_from_slice(&v[kvh * hd..(kvh + 1) * hd]);
            }

            quantize_act_row(&attn_cat, &mut xq_qs, &mut xq_sc);
            layer.attn_output.matvec_batch(&xq_qs, &xq_sc, 1, &mut proj);
            for i in 0..d {
                h[i] += proj[i];
            }

            rmsnorm(&h, &layer.ffn_norm, self.rms_eps, &mut xn);
            quantize_act_row(&xn, &mut xq_qs, &mut xq_sc);
            layer.ffn_gate.matvec_batch(&xq_qs, &xq_sc, 1, &mut gate);
            layer.ffn_up.matvec_batch(&xq_qs, &xq_sc, 1, &mut up);
            swiglu_in_place(&mut gate, &up);
            quantize_act_row(&gate, &mut fq_qs, &mut fq_sc);
            layer.ffn_down.matvec_batch(&fq_qs, &fq_sc, 1, &mut proj);
            for i in 0..d {
                h[i] += proj[i];
            }
        }

        rmsnorm(&h, &self.output_norm, self.rms_eps, &mut xn);
        quantize_act_row(&xn, &mut xq_qs, &mut xq_sc);
        let head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
        head.matvec_batch(&xq_qs, &xq_sc, 1, &mut self.bos_log_probs);
        log_softmax_in_place(&mut self.bos_log_probs);
    }
}

#[inline]
fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn rmsnorm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn apply_rope_in_place(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    for i in 0..half {
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos[i] - x1 * sin[i];
        head[i + half] = x1 * cos[i] + x0 * sin[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_exp256_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.3)), _mm256_set1_ps(-87.3));
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);

    let n = _mm256_round_ps::<0x08>(_mm256_mul_ps(x, log2e));
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x));

    let c6 = _mm256_set1_ps(1.0 / 720.0);
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);

    let mut p = _mm256_fmadd_ps(c6, r, c5);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    let ni = _mm256_cvtps_epi32(n);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(ni, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2n)
}

#[inline]
fn swiglu_in_place(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { swiglu_avx2(gate, up) };
            return;
        }
    }
    for (g_slot, &u) in gate.iter_mut().zip(up.iter()) {
        let g = *g_slot;
        *g_slot = (g / (1.0 + (-g).exp())) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let neg_zero = _mm256_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 8 <= gate.len() {
        let g = unsafe { _mm256_loadu_ps(gate.as_ptr().add(i)) };
        let u = unsafe { _mm256_loadu_ps(up.as_ptr().add(i)) };
        let neg_g = _mm256_xor_ps(g, neg_zero);
        let denom = _mm256_add_ps(one, unsafe { fast_exp256_ps(neg_g) });
        let out = _mm256_mul_ps(_mm256_div_ps(g, denom), u);
        unsafe { _mm256_storeu_ps(gate.as_mut_ptr().add(i), out) };
        i += 8;
    }
    for j in i..gate.len() {
        let g = gate[j];
        gate[j] = (g / (1.0 + (-g).exp())) * up[j];
    }
}

#[inline]
fn log_softmax_in_place(z: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { log_softmax_avx2(z) };
            return;
        }
    }
    log_softmax_scalar(z);
}

#[inline]
fn log_softmax_scalar(z: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in z.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in z.iter() {
        sum_exp += f64::from((v - max_v).exp());
    }
    let lse = max_v + (sum_exp.ln() as f32);
    for v in z.iter_mut() {
        *v -= lse;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_softmax_avx2(z: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = z.len();
    if n < 8 {
        log_softmax_scalar(z);
        return;
    }
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(z.as_ptr().add(i)) };
        vmax = _mm256_max_ps(vmax, v);
        i += 8;
    }
    let mut max_arr = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(max_arr.as_mut_ptr(), vmax) };
    let mut max_v = max_arr.into_iter().fold(f32::NEG_INFINITY, f32::max);
    for &v in &z[i..] {
        if v > max_v {
            max_v = v;
        }
    }

    let vmax_b = _mm256_set1_ps(max_v);
    let mut vsum_lo = _mm256_setzero_pd();
    let mut vsum_hi = _mm256_setzero_pd();
    i = 0;
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(z.as_ptr().add(i)) };
        let e = unsafe { fast_exp256_ps(_mm256_sub_ps(v, vmax_b)) };
        vsum_lo = _mm256_add_pd(vsum_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
        vsum_hi = _mm256_add_pd(vsum_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
        i += 8;
    }
    let mut sum_arr = [0.0f64; 4];
    unsafe { _mm256_storeu_pd(sum_arr.as_mut_ptr(), _mm256_add_pd(vsum_lo, vsum_hi)) };
    let mut sum_exp: f64 = sum_arr.into_iter().sum();
    for &v in &z[i..] {
        sum_exp += f64::from((v - max_v).exp());
    }

    let lse = max_v + (sum_exp.ln() as f32);
    let vlse = _mm256_set1_ps(lse);
    i = 0;
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(z.as_ptr().add(i)) };
        unsafe { _mm256_storeu_ps(z.as_mut_ptr().add(i), _mm256_sub_ps(v, vlse)) };
        i += 8;
    }
    for v in &mut z[i..] {
        *v -= lse;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_avx2(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss = unsafe { dot_f32_avx2(x, x) };
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    use std::arch::x86_64::*;
    let vinv = _mm256_set1_ps(inv);
    let n = x.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        let vw = unsafe { _mm256_loadu_ps(w.as_ptr().add(i)) };
        unsafe {
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw))
        };
        i += 8;
    }
    while i < n {
        out[i] = x[i] * inv * w[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_in_place_avx2(x: &mut [f32], w: &[f32], eps: f32) {
    let ss = unsafe { dot_f32_avx2(x, x) };
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    use std::arch::x86_64::*;
    let vinv = _mm256_set1_ps(inv);
    let n = x.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        let vw = unsafe { _mm256_loadu_ps(w.as_ptr().add(i)) };
        unsafe {
            _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw))
        };
        i += 8;
    }
    while i < n {
        x[i] = x[i] * inv * w[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_weights_avx2(scores: &mut [f32], max_sc: f32) {
    use std::arch::x86_64::*;
    let n = scores.len();
    let vmax = _mm256_set1_ps(max_sc);
    let mut vsum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let vs = unsafe { _mm256_loadu_ps(scores.as_ptr().add(i)) };
        let vp = unsafe { fast_exp256_ps(_mm256_sub_ps(vs, vmax)) };
        unsafe { _mm256_storeu_ps(scores.as_mut_ptr().add(i), vp) };
        vsum = _mm256_add_ps(vsum, vp);
        i += 8;
    }
    let s1 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let mut sum_p = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
    while i < n {
        let p = (scores[i] - max_sc).exp();
        scores[i] = p;
        sum_p += p;
        i += 1;
    }
    let inv_sum = 1.0f32 / sum_p;
    let vinv = _mm256_set1_ps(inv_sum);
    i = 0;
    while i + 8 <= n {
        let vp = unsafe { _mm256_loadu_ps(scores.as_ptr().add(i)) };
        unsafe { _mm256_storeu_ps(scores.as_mut_ptr().add(i), _mm256_mul_ps(vp, vinv)) };
        i += 8;
    }
    while i < n {
        scores[i] *= inv_sum;
        i += 1;
    }
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= a.len() {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < a.len() {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va0 = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        let va1 = unsafe { _mm256_loadu_ps(a.as_ptr().add(i + 8)) };
        let vb1 = unsafe { _mm256_loadu_ps(b.as_ptr().add(i + 8)) };
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let s1 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    let mut sum = _mm_cvtss_f32(s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[inline]
fn axpy_f32_scalar(dst: &mut [f32], alpha: f32, src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], alpha: f32, src: &[f32]) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let vd = unsafe { _mm256_loadu_ps(dst.as_ptr().add(i)) };
        let vs = unsafe { _mm256_loadu_ps(src.as_ptr().add(i)) };
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(va, vs, vd)) };
        i += 8;
    }
    while i < n {
        dst[i] += alpha * src[i];
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Radix Prefix-Trie KV-Cache
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct CacheNode {
    parent: i32,
    tok: u16,
    depth: u16,
    children: Vec<(u16, u16)>,
    last_tick: u64,
    lp_slot: i16,
    in_use: bool,
}

impl Default for CacheNode {
    fn default() -> Self {
        Self {
            parent: -1,
            tok: 0,
            depth: 0,
            children: Vec::new(),
            last_tick: 0,
            lp_slot: -1,
            in_use: false,
        }
    }
}

/// Reusable Radix Prefix-Trie KV-Cache + scratch workspace for `NeuralLm`.
pub struct NeuralKvCache {
    bound_model_id: u64,
    n_layers: usize,
    kv_dim: usize,
    n_vocab: usize,
    tick: u64,
    nodes: Vec<CacheNode>,
    /// Layout: `[layer * MAX_CACHE_NODES * kv_dim + slot * kv_dim + c]` (L2-resident per layer).
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    /// Pool of `[MAX_LOGPROB_SLOTS * n_vocab]` materialized `log_softmax` distributions.
    lp_pool: Vec<f32>,
    lp_owner: [i32; MAX_LOGPROB_SLOTS],
    lp_tick: [u64; MAX_LOGPROB_SLOTS],

    // Reusable forward scratch buffers (zero steady-state heap allocations).
    h_buf: Vec<f32>,
    xn_buf: Vec<f32>,
    xq_buf: ActBuf,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_buf: Vec<f32>,
    proj_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    fq_buf: ActBuf,
    logits_xq_buf: ActBuf,
    logits_out_buf: Vec<f32>,
    scores_scratch: Vec<f32>,
    anc_flat: Vec<u16>,
    anc_ranges: Vec<(u32, u32)>,
}

impl Default for NeuralKvCache {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuralKvCache {
    pub const fn new() -> Self {
        Self {
            bound_model_id: 0,
            n_layers: 0,
            kv_dim: 0,
            n_vocab: 0,
            tick: 1,
            nodes: Vec::new(),
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            lp_pool: Vec::new(),
            lp_owner: [-1; MAX_LOGPROB_SLOTS],
            lp_tick: [0; MAX_LOGPROB_SLOTS],
            h_buf: Vec::new(),
            xn_buf: Vec::new(),
            xq_buf: ActBuf {
                qs: Vec::new(),
                scales: Vec::new(),
            },
            q_buf: Vec::new(),
            k_buf: Vec::new(),
            v_buf: Vec::new(),
            attn_buf: Vec::new(),
            proj_buf: Vec::new(),
            gate_buf: Vec::new(),
            up_buf: Vec::new(),
            fq_buf: ActBuf {
                qs: Vec::new(),
                scales: Vec::new(),
            },
            logits_xq_buf: ActBuf {
                qs: Vec::new(),
                scales: Vec::new(),
            },
            logits_out_buf: Vec::new(),
            scores_scratch: Vec::new(),
            anc_flat: Vec::new(),
            anc_ranges: Vec::new(),
        }
    }

    pub fn bind(&mut self, lm: &NeuralLm) {
        if self.bound_model_id == lm.model_id {
            return;
        }
        let kv_dim = lm.n_head_kv * lm.head_dim;
        self.bound_model_id = lm.model_id;
        self.n_layers = lm.n_layers;
        self.kv_dim = kv_dim;
        self.n_vocab = lm.n_vocab;
        self.tick = 1;
        self.nodes.clear();
        self.nodes.resize_with(MAX_CACHE_NODES, CacheNode::default);
        self.k_cache.resize(lm.n_layers * MAX_CACHE_NODES * kv_dim, 0.0);
        self.v_cache.resize(lm.n_layers * MAX_CACHE_NODES * kv_dim, 0.0);
        self.lp_pool.resize(MAX_LOGPROB_SLOTS * lm.n_vocab, 0.0);
        self.reset_to_bos(lm);
    }

    fn reset_to_bos(&mut self, lm: &NeuralLm) {
        let kv_dim = self.kv_dim;
        for n in &mut self.nodes {
            n.children.clear();
            n.in_use = false;
            n.lp_slot = -1;
        }
        self.lp_owner = [-1; MAX_LOGPROB_SLOTS];
        self.lp_tick = [0; MAX_LOGPROB_SLOTS];

        self.tick += 1;
        self.nodes[0] = CacheNode {
            parent: -1,
            tok: lm.bos_id,
            depth: 0,
            children: Vec::with_capacity(16),
            last_tick: self.tick,
            lp_slot: 0,
            in_use: true,
        };
        for l in 0..lm.n_layers {
            let dst_off = l * MAX_CACHE_NODES * kv_dim;
            self.k_cache[dst_off..dst_off + kv_dim]
                .copy_from_slice(&lm.bos_k[l * kv_dim..(l + 1) * kv_dim]);
            self.v_cache[dst_off..dst_off + kv_dim]
                .copy_from_slice(&lm.bos_v[l * kv_dim..(l + 1) * kv_dim]);
        }
        self.lp_pool[..lm.n_vocab].copy_from_slice(&lm.bos_log_probs);
        self.lp_owner[0] = 0;
        self.lp_tick[0] = u64::MAX; // Root <BOS> log_probs stay pinned in slot 0 forever.
    }

    #[inline]
    pub fn peek_child(&self, parent: u16, tok: u16) -> Option<u16> {
        self.nodes[usize::from(parent)]
            .children
            .iter()
            .find(|&&(t, _)| t == tok)
            .map(|&(_, child)| child)
    }

    #[inline]
    pub fn find_child(&mut self, parent: u16, tok: u16) -> Option<u16> {
        let next = self.nodes[usize::from(parent)]
            .children
            .iter()
            .find(|&&(t, _)| t == tok)
            .map(|&(_, child)| child)?;
        self.tick += 1;
        self.nodes[usize::from(next)].last_tick = self.tick;
        let lp = self.nodes[usize::from(next)].lp_slot;
        if lp >= 0 {
            self.lp_tick[lp as usize] = self.tick;
        }
        Some(next)
    }

    #[inline]
    pub fn has_log_probs(&self, node: u16) -> bool {
        self.nodes[usize::from(node)].lp_slot >= 0
    }

    #[inline]
    pub fn log_probs(&self, node: u16) -> &[f32] {
        let slot = self.nodes[usize::from(node)].lp_slot;
        assert!(slot >= 0, "requested log_probs on node without materialized logits");
        let base = (slot as usize) * self.n_vocab;
        &self.lp_pool[base..base + self.n_vocab]
    }

    /// Returns `node`'s materialized `[V]` log-softmax slice, rematerializing it in-place
    /// if its `lp_pool` slot was evicted since `node` was evaluated.
    #[inline]
    pub fn ensure_log_probs(&mut self, lm: &NeuralLm, node: u16) -> &[f32] {
        if !self.has_log_probs(node) {
            self.recompute_node_logits(lm, node);
        }
        self.log_probs(node)
    }

    #[inline]
    pub fn node_depth(&self, node: u16) -> u16 {
        self.nodes[usize::from(node)].depth
    }

    fn alloc_lp_slot(
        &mut self,
        owner_node: u16,
        pinned_nodes: Option<&[bool; MAX_CACHE_NODES]>,
    ) -> i16 {
        let existing = self.nodes[usize::from(owner_node)].lp_slot;
        if existing >= 0 {
            self.tick += 1;
            self.lp_tick[existing as usize] = self.tick;
            return existing;
        }
        // Slot 0 is reserved for root `<BOS>`.
        let mut best_slot = 0usize;
        let mut best_tick = u64::MAX;
        for s in 1..MAX_LOGPROB_SLOTS {
            let prev_owner = self.lp_owner[s];
            if prev_owner < 0 {
                best_slot = s;
                break;
            }
            if pinned_nodes.is_some_and(|p| p[prev_owner as usize]) {
                continue;
            }
            if self.lp_tick[s] < best_tick {
                best_tick = self.lp_tick[s];
                best_slot = s;
            }
        }
        assert!(
            best_slot > 0,
            "lp_pool exhausted: pinned nodes exceeded MAX_LOGPROB_SLOTS - 1"
        );
        let prev = self.lp_owner[best_slot];
        if prev >= 0 {
            self.nodes[prev as usize].lp_slot = -1;
        }
        self.tick += 1;
        self.lp_owner[best_slot] = i32::from(owner_node);
        self.lp_tick[best_slot] = self.tick;
        self.nodes[usize::from(owner_node)].lp_slot = best_slot as i16;
        best_slot as i16
    }

    fn free_slot_count(&self) -> usize {
        self.nodes.iter().filter(|n| !n.in_use).count()
    }

    /// Reclaims unused leaf branches while preserving every ancestor of `protected_nodes`.
    pub fn ensure_capacity(&mut self, lm: &NeuralLm, needed: usize, protected_nodes: &[u16]) {
        if self.free_slot_count() >= needed {
            return;
        }
        let mut keep = [false; MAX_CACHE_NODES];
        keep[0] = true;
        for &n in protected_nodes {
            let mut cur = i32::from(n);
            while cur >= 0 {
                let idx = cur as usize;
                if keep[idx] {
                    break;
                }
                keep[idx] = true;
                cur = self.nodes[idx].parent;
            }
        }

        // Evict oldest unprotected leaves iteratively so trie parent->children links stay consistent.
        while self.free_slot_count() < needed {
            let mut victim: Option<usize> = None;
            let mut oldest = u64::MAX;
            for (idx, (&is_kept, nd)) in keep
                .iter()
                .zip(self.nodes.iter())
                .enumerate()
                .take(MAX_CACHE_NODES)
                .skip(1)
            {
                if nd.in_use && !is_kept && nd.children.is_empty() && nd.last_tick < oldest {
                    oldest = nd.last_tick;
                    victim = Some(idx);
                }
            }
            let Some(v) = victim else {
                // Pathological overflow: reset cleanly to `<BOS>`.
                self.reset_to_bos(lm);
                return;
            };
            let parent = self.nodes[v].parent;
            if parent >= 0 {
                self.nodes[parent as usize]
                    .children
                    .retain(|&(_, child)| usize::from(child) != v);
            }
            let lp = self.nodes[v].lp_slot;
            if lp > 0 {
                self.lp_owner[lp as usize] = -1;
                self.lp_tick[lp as usize] = 0;
            }
            self.nodes[v].in_use = false;
            self.nodes[v].lp_slot = -1;
            self.nodes[v].children.clear();
        }
    }

    fn alloc_node_slot(&mut self, parent: u16, tok: u16) -> Option<u16> {
        assert!(
            self.nodes[usize::from(parent)].in_use,
            "cannot allocate KV-Cache child under inactive parent slot {parent}"
        );
        let slot = (1..MAX_CACHE_NODES).find(|&i| !self.nodes[i].in_use)? as u16;
        let depth = self.nodes[usize::from(parent)].depth.saturating_add(1);
        self.tick += 1;
        self.nodes[usize::from(slot)] = CacheNode {
            parent: i32::from(parent),
            tok,
            depth,
            children: Vec::new(),
            last_tick: self.tick,
            lp_slot: -1,
            in_use: true,
        };
        self.nodes[usize::from(parent)].children.push((tok, slot));
        Some(slot)
    }

    /// Ensures `context_tokens` (after `<BOS>`) are in the KV-Cache and that the returned
    /// tip node has materialized `log_probs` ready for 0-forward first-character lookups.
    pub fn prepare_context(&mut self, lm: &NeuralLm, context_tokens: &[u16]) -> u16 {
        self.bind(lm);
        // Reserve room for composition tokens within `lm.max_pos`.
        let max_ctx = lm.max_pos.saturating_sub(40).min(224);
        let ctx = if context_tokens.len() > max_ctx {
            lm.trim_leading_utf8_continuations(&context_tokens[context_tokens.len() - max_ctx..])
        } else {
            context_tokens
        };
        if ctx.is_empty() {
            return 0;
        }

        let mut cur = 0u16;
        let mut matched = 0usize;
        while matched < ctx.len() {
            if let Some(child) = self.find_child(cur, ctx[matched]) {
                cur = child;
                matched += 1;
            } else {
                break;
            }
        }

        let rem = &ctx[matched..];
        if rem.is_empty() {
            if !self.has_log_probs(cur) {
                // Recompute tip node alone to rematerialize its evicted `log_probs` slot.
                self.recompute_node_logits(lm, cur);
            }
            return cur;
        }

        self.ensure_capacity(lm, rem.len() + 32, &[cur]);
        if !self.nodes[usize::from(cur)].in_use {
            // `ensure_capacity` fell back to full `<BOS>` reset.
            return self.prepare_context(lm, ctx);
        }

        // Allocate all uncached context tokens (`<= 224`) and run one batched forward pass so
        // model weights stream once; only the final tip token materializes `lm_head` logits.
        let mut batch_slots = Vec::with_capacity(rem.len());
        let mut batch_logits = Vec::with_capacity(rem.len());
        for (k, &tok) in rem.iter().enumerate() {
            let slot = self
                .alloc_node_slot(cur, tok)
                .expect("capacity ensured prior to alloc_node_slot");
            batch_slots.push(slot);
            batch_logits.push(k + 1 == rem.len());
            cur = slot;
        }
        self.forward_allocated_nodes(lm, &batch_slots, &batch_logits, None);
        cur
    }

    fn recompute_node_logits(&mut self, lm: &NeuralLm, slot: u16) {
        self.forward_allocated_nodes(lm, &[slot], &[true], None);
    }

    fn ancestor_tokens(&self, node: u16) -> Vec<u16> {
        let mut toks = Vec::with_capacity(usize::from(self.nodes[usize::from(node)].depth));
        let mut cur = i32::from(node);
        while cur > 0 {
            let nd = &self.nodes[cur as usize];
            toks.push(nd.tok);
            cur = nd.parent;
        }
        toks.reverse();
        toks
    }

    /// Evaluates exact $\sum_{j=0}^{L-1} \ln P_{\text{LM}}(t_j \mid \text{root\_node}, t_{<j})$ for a batch of
    /// token sequences starting from `root_node`. Safe under arbitrary sequence lengths and cache
    /// overflow resets.
    pub fn score_sequences_tree_batched(
        &mut self,
        lm: &NeuralLm,
        root_node: u16,
        seqs: &[&[u16]],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; seqs.len()];
        if seqs.is_empty() {
            return out;
        }
        self.bind(lm);
        let ctx_toks = if usize::from(root_node) < self.nodes.len()
            && self.nodes[usize::from(root_node)].in_use
        {
            self.ancestor_tokens(root_node)
        } else {
            Vec::new()
        };
        let _ = self.score_sequences_with_context(lm, &ctx_toks, seqs, |si, _, lp| {
            out[si] += lp;
        });
        out
    }

    /// Evaluates per-token causal log-probabilities $\ln P_{\text{LM}}(t_j \mid C, t_{<j})$ for
    /// all sequences in `seqs` conditioned on `context_tokens`, invoking `on_token_lp(seq_idx, tok_pos, lp)`
    /// once per token and returning the active `root_node` (guaranteed resident with `log_probs`).
    pub fn score_sequences_with_context<F>(
        &mut self,
        lm: &NeuralLm,
        context_tokens: &[u16],
        seqs: &[&[u16]],
        mut on_token_lp: F,
    ) -> u16
    where
        F: FnMut(usize, usize, f32),
    {
        self.score_sequences_from_offsets(lm, context_tokens, seqs, None, |si, pos, dist| {
            on_token_lp(si, pos, dist[usize::from(seqs[si][pos])]);
        })
    }

    /// Evaluates full-vocabulary causal `log_softmax` slices `&[f32]` at every token position
    /// `pos >= start_offsets[seq_idx]` (or `0` when `start_offsets` is `None`) across `seqs`
    /// conditioned on `context_tokens`, invoking `on_step_dist(seq_idx, tok_pos, log_probs)`
    /// without copying `[V]` distributions and skipping redundant `lm_head` work on already-scored
    /// prefix tokens `0..start_offsets[seq_idx].saturating_sub(1)`.
    ///
    /// Counts actual missing Prefix-Trie nodes per chunk (`<= MAX_LOGPROB_SLOTS - 8`), supports
    /// arbitrarily long individual sequences via sliding prefix chunks, and automatically
    /// re-anchors `root_node` via `prepare_context` if `ensure_capacity` ever resets to `<BOS>`.
    pub fn score_sequences_from_offsets<F>(
        &mut self,
        lm: &NeuralLm,
        context_tokens: &[u16],
        seqs: &[&[u16]],
        start_offsets: Option<&[usize]>,
        mut on_step_dist: F,
    ) -> u16
    where
        F: FnMut(usize, usize, &[f32]),
    {
        if let Some(offs) = start_offsets {
            assert_eq!(offs.len(), seqs.len());
        }
        let mut root_node = self.prepare_context(lm, context_tokens);
        if seqs.is_empty() {
            return root_node;
        }

        // Maximum newly evaluated/rematerialized nodes per batched forward pass, and maximum
        // unique non-zero `lp_pool` slots pinned simultaneously within a single chunk
        // (`CHUNK_LP_BUDGET <= MAX_LOGPROB_SLOTS - 8` guarantees zero intra-chunk self-eviction).
        const CHUNK_NODE_BUDGET: usize = 96;
        const CHUNK_LP_BUDGET: usize = MAX_LOGPROB_SLOTS - 8;

        // Track how many leading tokens of each sequence require no `log_probs` emission.
        let mut progress: Vec<usize> = match start_offsets {
            Some(offs) => seqs
                .iter()
                .zip(offs.iter())
                .map(|(s, &o)| o.min(s.len()))
                .collect(),
            None => vec![0usize; seqs.len()],
        };
        let mut start_si = 0usize;
        let mut anchor_pos = 0usize;
        let mut anchor_root = root_node;

        while start_si < seqs.len() {
            if progress[start_si] >= seqs[start_si].len() {
                if anchor_pos > 0 {
                    anchor_pos = 0;
                    if !self.nodes[usize::from(root_node)].in_use {
                        root_node = self.prepare_context(lm, context_tokens);
                    }
                    anchor_root = root_node;
                }
                start_si += 1;
                continue;
            }

            let base_root = if anchor_pos > 0 { anchor_root } else { root_node };
            // Walk the already-cached prefix of `seqs[start_si]` so `ensure_capacity` preserves
            // both `base_root` and `seqs[start_si]`'s active KV chain across chunks.
            let mut active_tip = base_root;
            let walk_limit = progress[start_si].saturating_sub(1).max(anchor_pos);
            let mut cached_pos = anchor_pos;
            for &t in &seqs[start_si][anchor_pos..walk_limit] {
                if let Some(ch) = self.peek_child(active_tip, t) {
                    active_tip = ch;
                    cached_pos += 1;
                } else {
                    break;
                }
            }

            // If a single sequence exceeds the physical tree depth (`> MAX_CACHE_NODES - budget`),
            // slide its conditioning window to the trailing `max_pos - 40` tokens iteratively.
            if usize::from(self.nodes[usize::from(active_tip)].depth) + CHUNK_NODE_BUDGET + 16
                > MAX_CACHE_NODES
            {
                let done = cached_pos;
                let max_ctx = lm.max_pos.saturating_sub(40).min(224);
                let total_pref = context_tokens.len() + done;
                let keep = total_pref.min(max_ctx);
                let mut slide_ctx = Vec::with_capacity(keep);
                let skip = total_pref - keep;
                if skip < context_tokens.len() {
                    slide_ctx.extend_from_slice(&context_tokens[skip..]);
                    slide_ctx.extend_from_slice(&seqs[start_si][..done]);
                } else {
                    let seq_skip = skip - context_tokens.len();
                    slide_ctx.extend_from_slice(&seqs[start_si][seq_skip..done]);
                }
                anchor_pos = done;
                anchor_root = self.prepare_context(lm, lm.trim_leading_utf8_continuations(&slide_ctx));
                continue;
            }

            self.ensure_capacity(lm, CHUNK_NODE_BUDGET + 8, &[active_tip]);
            if anchor_pos == 0 {
                if !self.nodes[usize::from(root_node)].in_use {
                    root_node = self.prepare_context(lm, context_tokens);
                }
                anchor_root = root_node;
            } else if !self.nodes[usize::from(anchor_root)].in_use {
                // Re-anchor sliding window after a `<BOS>` reset.
                let max_ctx = lm.max_pos.saturating_sub(40).min(224);
                let total_pref = context_tokens.len() + anchor_pos;
                let keep = total_pref.min(max_ctx);
                let mut slide_ctx = Vec::with_capacity(keep);
                let skip = total_pref - keep;
                if skip < context_tokens.len() {
                    slide_ctx.extend_from_slice(&context_tokens[skip..]);
                    slide_ctx.extend_from_slice(&seqs[start_si][..anchor_pos]);
                } else {
                    slide_ctx.extend_from_slice(&seqs[start_si][skip - context_tokens.len()..anchor_pos]);
                }
                anchor_root = self.prepare_context(lm, lm.trim_leading_utf8_continuations(&slide_ctx));
            }

            let cur_base_root = if anchor_pos > 0 { anchor_root } else { root_node };
            if progress[start_si] == anchor_pos && !self.has_log_probs(cur_base_root) {
                self.recompute_node_logits(lm, cur_base_root);
            }
            let root_lp = self.nodes[usize::from(cur_base_root)].lp_slot;
            if root_lp > 0 {
                self.tick += 1;
                self.lp_tick[root_lp as usize] = self.tick;
            }

            let mut chunk_lp_pinned = [false; MAX_CACHE_NODES];
            let mut chunk_lp_count = 0usize;
            let mut remat_slots: Vec<u16> = Vec::new();
            let mut new_slots: Vec<(u16, bool)> = Vec::new();
            // `(seq_idx, seq_base_offset, seq_root_slot, target_end_tok_exclusive)`
            let mut scheduled: Vec<(usize, usize, u16, usize)> = Vec::new();

            let iter_end = if anchor_pos > 0 { start_si + 1 } else { seqs.len() };
            for si in start_si..iter_end {
                let base_off = if si == start_si { anchor_pos } else { 0 };
                let seq_root = if base_off > 0 { anchor_root } else { root_node };
                let seq = &seqs[si][base_off..];
                let rel_prog = progress[si] - base_off;
                if rel_prog >= seq.len() {
                    continue;
                }
                if rel_prog == 0 {
                    let need_pin = seq_root > 0 && !chunk_lp_pinned[usize::from(seq_root)];
                    let need_remat =
                        !self.has_log_probs(seq_root) && !remat_slots.contains(&seq_root);
                    if (need_pin && chunk_lp_count >= CHUNK_LP_BUDGET)
                        || (need_remat && remat_slots.len() + new_slots.len() >= CHUNK_NODE_BUDGET)
                    {
                        break;
                    }
                    if need_pin {
                        chunk_lp_pinned[usize::from(seq_root)] = true;
                        chunk_lp_count += 1;
                    }
                    if need_remat {
                        remat_slots.push(seq_root);
                    }
                }

                // Walk from `seq_root` down through `0..seq.len() - 1`, pinning every parent node
                // whose `log_probs` will be read in this chunk (`need_logits == true`) so hot-cache
                // hits and newly materialized nodes together never exceed `CHUNK_LP_BUDGET`.
                let mut cur = seq_root;
                let mut reached_parent_for_pos = 0usize; // parent `seq_root` covers `rel_pos == 0`
                for (d, &tok) in seq.iter().enumerate().take(seq.len().saturating_sub(1)) {
                    let need_logits = d + 1 >= rel_prog;
                    if let Some(existing) = self.find_child(cur, tok) {
                        let need_pin =
                            need_logits && existing > 0 && !chunk_lp_pinned[usize::from(existing)];
                        if need_pin && chunk_lp_count >= CHUNK_LP_BUDGET {
                            break;
                        }
                        if let Some(pos) = new_slots.iter().position(|&(s, _)| s == existing) {
                            if need_logits {
                                new_slots[pos].1 = true;
                            }
                        } else if need_logits
                            && !self.has_log_probs(existing)
                            && !remat_slots.contains(&existing)
                        {
                            if remat_slots.len() + new_slots.len() >= CHUNK_NODE_BUDGET {
                                break;
                            }
                            remat_slots.push(existing);
                        }
                        if need_pin {
                            chunk_lp_pinned[usize::from(existing)] = true;
                            chunk_lp_count += 1;
                        }
                        cur = existing;
                        reached_parent_for_pos = d + 1;
                    } else {
                        let need_pin = need_logits;
                        if (need_pin && chunk_lp_count >= CHUNK_LP_BUDGET)
                            || remat_slots.len() + new_slots.len() >= CHUNK_NODE_BUDGET
                        {
                            break;
                        }
                        let child = self
                            .alloc_node_slot(cur, tok)
                            .expect("capacity ensured for CHUNK_NODE_BUDGET");
                        if need_pin && child > 0 {
                            chunk_lp_pinned[usize::from(child)] = true;
                            chunk_lp_count += 1;
                        }
                        new_slots.push((child, need_logits));
                        cur = child;
                        reached_parent_for_pos = d + 1;
                    }
                }

                let scorable_rel_end = (reached_parent_for_pos + 1).min(seq.len());
                if scorable_rel_end > rel_prog {
                    scheduled.push((si, base_off, seq_root, base_off + scorable_rel_end));
                }
                if scorable_rel_end < seq.len() {
                    // Budget filled mid-sequence: flush this batch first, then resume `si`.
                    break;
                }
            }

            if !remat_slots.is_empty() || !new_slots.is_empty() {
                remat_slots.sort_unstable_by_key(|&s| self.nodes[usize::from(s)].depth);
                let total = remat_slots.len() + new_slots.len();
                let mut eval_slots = Vec::with_capacity(total);
                let mut want_logits = Vec::with_capacity(total);
                for &s in &remat_slots {
                    eval_slots.push(s);
                    want_logits.push(true);
                }
                for &(s, wl) in &new_slots {
                    eval_slots.push(s);
                    want_logits.push(wl);
                }
                self.forward_allocated_nodes(lm, &eval_slots, &want_logits, Some(&chunk_lp_pinned));
            }

            for (si, base_off, seq_root, target_end) in scheduled {
                let seq = &seqs[si][base_off..target_end];
                let rel_from = progress[si] - base_off;
                let mut cur = seq_root;
                for (d, &tok) in seq.iter().enumerate() {
                    if d >= rel_from {
                        on_step_dist(si, base_off + d, self.log_probs(cur));
                    }
                    if d + 1 < seq.len() {
                        cur = self
                            .peek_child(cur, tok)
                            .expect("scheduled prefix node must exist");
                    }
                }
                progress[si] = target_end;
            }
        }

        if !self.nodes[usize::from(root_node)].in_use {
            root_node = self.prepare_context(lm, context_tokens);
        }

        if !self.has_log_probs(root_node) {
            self.recompute_node_logits(lm, root_node);
        }
        root_node
    }

    /// Runs a single batched tree-masked Transformer pass over `slots` (which must be in
    /// topological parent-before-child order) and materializes `log_probs` where `want_logits[m]`.
    fn forward_allocated_nodes(
        &mut self,
        lm: &NeuralLm,
        slots: &[u16],
        want_logits: &[bool],
        pinned_nodes: Option<&[bool; MAX_CACHE_NODES]>,
    ) {
        if slots.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { self.forward_allocated_nodes_avx2(lm, slots, want_logits, pinned_nodes) };
                return;
            }
        }
        self.forward_allocated_nodes_portable(lm, slots, want_logits, pinned_nodes);
    }

    fn prepare_forward_buffers(&mut self, lm: &NeuralLm, slots: &[u16]) {
        let bsz = slots.len();
        let d = lm.n_embd;
        let kv_dim = self.kv_dim;
        let ff = lm.n_ff;
        let d_blks = d / Q8_BLOCK_LEN;
        let ff_blks = ff / Q8_BLOCK_LEN;

        // Flatten ancestor slot chains `[0, ..., slots[m]]` into reusable `anc_flat` + `anc_ranges`
        // (zero heap allocations per forward call).
        self.anc_flat.clear();
        self.anc_ranges.clear();
        if self.anc_ranges.capacity() < bsz {
            self.anc_ranges.reserve(bsz - self.anc_ranges.capacity());
        }
        for &s in slots {
            let start = self.anc_flat.len();
            let mut cur = i32::from(s);
            while cur >= 0 {
                self.anc_flat.push(cur as u16);
                cur = self.nodes[cur as usize].parent;
            }
            let end = self.anc_flat.len();
            self.anc_flat[start..end].reverse();
            self.anc_ranges.push((start as u32, end as u32));
        }

        ensure_f32_len(&mut self.h_buf, bsz * d);
        ensure_f32_len(&mut self.xn_buf, bsz * d);
        self.xq_buf.ensure_blocks(bsz * d_blks);
        ensure_f32_len(&mut self.q_buf, bsz * d);
        ensure_f32_len(&mut self.k_buf, bsz * kv_dim);
        ensure_f32_len(&mut self.v_buf, bsz * kv_dim);
        ensure_f32_len(&mut self.attn_buf, bsz * d);
        ensure_f32_len(&mut self.proj_buf, bsz * d);
        ensure_f32_len(&mut self.gate_buf, bsz * ff);
        ensure_f32_len(&mut self.up_buf, bsz * ff);
        self.fq_buf.ensure_blocks(bsz * ff_blks);

        for (m, &s) in slots.iter().enumerate() {
            let tok = usize::from(self.nodes[usize::from(s)].tok);
            lm.token_embd
                .dequant_row(tok, &mut self.h_buf[m * d..(m + 1) * d]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_allocated_nodes_avx2(
        &mut self,
        lm: &NeuralLm,
        slots: &[u16],
        want_logits: &[bool],
        pinned_nodes: Option<&[bool; MAX_CACHE_NODES]>,
    ) {
        use std::arch::x86_64::*;

        self.prepare_forward_buffers(lm, slots);
        let bsz = slots.len();
        let d = lm.n_embd;
        let kv_dim = self.kv_dim;
        let ff = lm.n_ff;
        let hd = lm.head_dim;
        let half_hd = hd / 2;
        let d_blks = d / Q8_BLOCK_LEN;
        let ff_blks = ff / Q8_BLOCK_LEN;
        let scale_qk = 1.0f32 / (hd as f32).sqrt();
        let group = lm.n_head / lm.n_head_kv;

        let has_vnni = is_x86_feature_detected!("avxvnni");
        let matvec = |mat: &Q8Matrix, xq: &[i8], xd: &[f32], b: usize, out: &mut [f32]| unsafe {
            if has_vnni {
                mat.matvec_batch_vnni(xq, xd, b, out);
            } else {
                mat.matvec_batch_avx2(xq, xd, b, out);
            }
        };

        for l in 0..lm.n_layers {
            let layer = &lm.layers[l];
            for m in 0..bsz {
                let h_m = &self.h_buf[m * d..(m + 1) * d];
                let xn_m = &mut self.xn_buf[m * d..(m + 1) * d];
                unsafe {
                    rmsnorm_avx2(h_m, &layer.attn_norm, lm.rms_eps, xn_m);
                    quantize_act_row_avx2(
                        xn_m,
                        &mut self.xq_buf.qs[m * d..(m + 1) * d],
                        &mut self.xq_buf.scales[m * d_blks..(m + 1) * d_blks],
                    );
                }
            }

            matvec(
                &layer.attn_q,
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.q_buf[..bsz * d],
            );
            matvec(
                &layer.attn_k,
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.k_buf[..bsz * kv_dim],
            );
            matvec(
                &layer.attn_v,
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.v_buf[..bsz * kv_dim],
            );

            let l_cache_off = l * MAX_CACHE_NODES * kv_dim;
            for (m, &s) in slots.iter().enumerate() {
                let pos = usize::from(self.nodes[usize::from(s)].depth).min(lm.max_pos - 1);
                let cos = &lm.rope_cos[pos * half_hd..(pos + 1) * half_hd];
                let sin = &lm.rope_sin[pos * half_hd..(pos + 1) * half_hd];

                let q_m = &mut self.q_buf[m * d..(m + 1) * d];
                for qh in 0..lm.n_head {
                    let q_h = &mut q_m[qh * hd..(qh + 1) * hd];
                    unsafe { rmsnorm_in_place_avx2(q_h, &layer.attn_q_norm, lm.rms_eps) };
                    apply_rope_in_place(q_h, cos, sin);
                }

                let k_m = &mut self.k_buf[m * kv_dim..(m + 1) * kv_dim];
                for kh in 0..lm.n_head_kv {
                    let k_h = &mut k_m[kh * hd..(kh + 1) * hd];
                    unsafe { rmsnorm_in_place_avx2(k_h, &layer.attn_k_norm, lm.rms_eps) };
                    apply_rope_in_place(k_h, cos, sin);
                }

                let dst_kv = l_cache_off + usize::from(s) * kv_dim;
                self.k_cache[dst_kv..dst_kv + kv_dim].copy_from_slice(k_m);
                self.v_cache[dst_kv..dst_kv + kv_dim]
                    .copy_from_slice(&self.v_buf[m * kv_dim..(m + 1) * kv_dim]);
            }

            for m in 0..bsz {
                let (anc_s, anc_e) = self.anc_ranges[m];
                let anc = &self.anc_flat[anc_s as usize..anc_e as usize];
                let n_anc = anc.len();
                ensure_f32_len(&mut self.scores_scratch, n_anc);
                let q_m = &self.q_buf[m * d..(m + 1) * d];
                let out_m = &mut self.attn_buf[m * d..(m + 1) * d];

                for qh in 0..lm.n_head {
                    let kvh = qh / group;
                    let q_vec = &q_m[qh * hd..(qh + 1) * hd];
                    let kv_head_off = kvh * hd;

                    let mut max_sc = f32::NEG_INFINITY;
                    let sc_slice = &mut self.scores_scratch[..n_anc];
                    for (ai, &a_slot) in anc.iter().enumerate() {
                        let k_off = l_cache_off + usize::from(a_slot) * kv_dim + kv_head_off;
                        let sc =
                            unsafe { dot_f32_avx2(q_vec, &self.k_cache[k_off..k_off + hd]) }
                                * scale_qk;
                        sc_slice[ai] = sc;
                        if sc > max_sc {
                            max_sc = sc;
                        }
                    }

                    unsafe { softmax_weights_avx2(sc_slice, max_sc) };

                    let head_out = &mut out_m[qh * hd..(qh + 1) * hd];
                    head_out.fill(0.0);
                    for (ai, &a_slot) in anc.iter().enumerate() {
                        let w = sc_slice[ai];
                        let v_off = l_cache_off + usize::from(a_slot) * kv_dim + kv_head_off;
                        unsafe {
                            axpy_f32_avx2(head_out, w, &self.v_cache[v_off..v_off + hd]);
                        }
                    }
                }
            }

            for m in 0..bsz {
                unsafe {
                    quantize_act_row_avx2(
                        &self.attn_buf[m * d..(m + 1) * d],
                        &mut self.xq_buf.qs[m * d..(m + 1) * d],
                        &mut self.xq_buf.scales[m * d_blks..(m + 1) * d_blks],
                    );
                }
            }
            matvec(
                &layer.attn_output,
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.proj_buf[..bsz * d],
            );
            let total_d = bsz * d;
            let mut idx = 0usize;
            while idx + 8 <= total_d {
                let vh = unsafe { _mm256_loadu_ps(self.h_buf.as_ptr().add(idx)) };
                let vp = unsafe { _mm256_loadu_ps(self.proj_buf.as_ptr().add(idx)) };
                unsafe { _mm256_storeu_ps(self.h_buf.as_mut_ptr().add(idx), _mm256_add_ps(vh, vp)) };
                idx += 8;
            }
            while idx < total_d {
                self.h_buf[idx] += self.proj_buf[idx];
                idx += 1;
            }

            for m in 0..bsz {
                let h_m = &self.h_buf[m * d..(m + 1) * d];
                let xn_m = &mut self.xn_buf[m * d..(m + 1) * d];
                unsafe {
                    rmsnorm_avx2(h_m, &layer.ffn_norm, lm.rms_eps, xn_m);
                    quantize_act_row_avx2(
                        xn_m,
                        &mut self.xq_buf.qs[m * d..(m + 1) * d],
                        &mut self.xq_buf.scales[m * d_blks..(m + 1) * d_blks],
                    );
                }
            }
            matvec(
                &layer.ffn_gate,
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.gate_buf[..bsz * ff],
            );
            matvec(
                &layer.ffn_up,
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.up_buf[..bsz * ff],
            );
            unsafe { swiglu_avx2(&mut self.gate_buf[..bsz * ff], &self.up_buf[..bsz * ff]) };
            for m in 0..bsz {
                unsafe {
                    quantize_act_row_avx2(
                        &self.gate_buf[m * ff..(m + 1) * ff],
                        &mut self.fq_buf.qs[m * ff..(m + 1) * ff],
                        &mut self.fq_buf.scales[m * ff_blks..(m + 1) * ff_blks],
                    );
                }
            }
            matvec(
                &layer.ffn_down,
                &self.fq_buf.qs[..bsz * ff],
                &self.fq_buf.scales[..bsz * ff_blks],
                bsz,
                &mut self.proj_buf[..bsz * d],
            );
            let mut idx = 0usize;
            while idx + 8 <= total_d {
                let vh = unsafe { _mm256_loadu_ps(self.h_buf.as_ptr().add(idx)) };
                let vp = unsafe { _mm256_loadu_ps(self.proj_buf.as_ptr().add(idx)) };
                unsafe { _mm256_storeu_ps(self.h_buf.as_mut_ptr().add(idx), _mm256_add_ps(vh, vp)) };
                idx += 8;
            }
            while idx < total_d {
                self.h_buf[idx] += self.proj_buf[idx];
                idx += 1;
            }
        }

        let n_lg = want_logits.iter().filter(|&&w| w).count();
        if n_lg == 0 {
            return;
        }
        self.logits_xq_buf.ensure_blocks(n_lg * d_blks);
        ensure_f32_len(&mut self.logits_out_buf, n_lg * lm.n_vocab);
        let norm_scratch = &mut self.xn_buf[..d];
        let mut lg_idx = 0usize;
        for (m, &want) in want_logits.iter().enumerate() {
            if want {
                unsafe {
                    rmsnorm_avx2(
                        &self.h_buf[m * d..(m + 1) * d],
                        &lm.output_norm,
                        lm.rms_eps,
                        norm_scratch,
                    );
                    quantize_act_row_avx2(
                        norm_scratch,
                        &mut self.logits_xq_buf.qs[lg_idx * d..(lg_idx + 1) * d],
                        &mut self.logits_xq_buf.scales[lg_idx * d_blks..(lg_idx + 1) * d_blks],
                    );
                }
                lg_idx += 1;
            }
        }

        matvec(
            lm.lm_head(),
            &self.logits_xq_buf.qs[..n_lg * d],
            &self.logits_xq_buf.scales[..n_lg * d_blks],
            n_lg,
            &mut self.logits_out_buf[..n_lg * lm.n_vocab],
        );

        let mut j = 0usize;
        for (m, &want) in want_logits.iter().enumerate() {
            if want {
                let lp_slot = self.alloc_lp_slot(slots[m], pinned_nodes) as usize;
                let src = &mut self.logits_out_buf[j * lm.n_vocab..(j + 1) * lm.n_vocab];
                unsafe { log_softmax_avx2(src) };
                self.lp_pool[lp_slot * lm.n_vocab..(lp_slot + 1) * lm.n_vocab].copy_from_slice(src);
                j += 1;
            }
        }
    }

    fn forward_allocated_nodes_portable(
        &mut self,
        lm: &NeuralLm,
        slots: &[u16],
        want_logits: &[bool],
        pinned_nodes: Option<&[bool; MAX_CACHE_NODES]>,
    ) {
        self.prepare_forward_buffers(lm, slots);
        let bsz = slots.len();
        let d = lm.n_embd;
        let kv_dim = self.kv_dim;
        let ff = lm.n_ff;
        let hd = lm.head_dim;
        let half_hd = hd / 2;
        let d_blks = d / Q8_BLOCK_LEN;
        let ff_blks = ff / Q8_BLOCK_LEN;
        let scale_qk = 1.0f32 / (hd as f32).sqrt();
        let group = lm.n_head / lm.n_head_kv;

        for l in 0..lm.n_layers {
            let layer = &lm.layers[l];
            for m in 0..bsz {
                rmsnorm(
                    &self.h_buf[m * d..(m + 1) * d],
                    &layer.attn_norm,
                    lm.rms_eps,
                    &mut self.xn_buf[m * d..(m + 1) * d],
                );
                quantize_act_row(
                    &self.xn_buf[m * d..(m + 1) * d],
                    &mut self.xq_buf.qs[m * d..(m + 1) * d],
                    &mut self.xq_buf.scales[m * d_blks..(m + 1) * d_blks],
                );
            }

            layer.attn_q.matvec_batch(
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.q_buf[..bsz * d],
            );
            layer.attn_k.matvec_batch(
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.k_buf[..bsz * kv_dim],
            );
            layer.attn_v.matvec_batch(
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.v_buf[..bsz * kv_dim],
            );

            let l_cache_off = l * MAX_CACHE_NODES * kv_dim;
            for (m, &s) in slots.iter().enumerate() {
                let pos = usize::from(self.nodes[usize::from(s)].depth).min(lm.max_pos - 1);
                let cos = &lm.rope_cos[pos * half_hd..(pos + 1) * half_hd];
                let sin = &lm.rope_sin[pos * half_hd..(pos + 1) * half_hd];

                let q_m = &mut self.q_buf[m * d..(m + 1) * d];
                for qh in 0..lm.n_head {
                    rmsnorm_in_place(&mut q_m[qh * hd..(qh + 1) * hd], &layer.attn_q_norm, lm.rms_eps);
                    apply_rope_in_place(&mut q_m[qh * hd..(qh + 1) * hd], cos, sin);
                }

                let k_m = &mut self.k_buf[m * kv_dim..(m + 1) * kv_dim];
                for kh in 0..lm.n_head_kv {
                    rmsnorm_in_place(&mut k_m[kh * hd..(kh + 1) * hd], &layer.attn_k_norm, lm.rms_eps);
                    apply_rope_in_place(&mut k_m[kh * hd..(kh + 1) * hd], cos, sin);
                }

                let dst_kv = l_cache_off + usize::from(s) * kv_dim;
                self.k_cache[dst_kv..dst_kv + kv_dim].copy_from_slice(k_m);
                self.v_cache[dst_kv..dst_kv + kv_dim]
                    .copy_from_slice(&self.v_buf[m * kv_dim..(m + 1) * kv_dim]);
            }

            for m in 0..bsz {
                let (anc_s, anc_e) = self.anc_ranges[m];
                let anc = &self.anc_flat[anc_s as usize..anc_e as usize];
                let n_anc = anc.len();
                ensure_f32_len(&mut self.scores_scratch, n_anc);
                let q_m = &self.q_buf[m * d..(m + 1) * d];
                let out_m = &mut self.attn_buf[m * d..(m + 1) * d];

                for qh in 0..lm.n_head {
                    let kvh = qh / group;
                    let q_vec = &q_m[qh * hd..(qh + 1) * hd];
                    let kv_head_off = kvh * hd;

                    let mut max_sc = f32::NEG_INFINITY;
                    let sc_slice = &mut self.scores_scratch[..n_anc];
                    for (ai, &a_slot) in anc.iter().enumerate() {
                        let k_off = l_cache_off + usize::from(a_slot) * kv_dim + kv_head_off;
                        let sc = dot_f32_scalar(q_vec, &self.k_cache[k_off..k_off + hd]) * scale_qk;
                        sc_slice[ai] = sc;
                        if sc > max_sc {
                            max_sc = sc;
                        }
                    }

                    let mut sum_p = 0.0f32;
                    for sc in sc_slice.iter_mut() {
                        let p = (*sc - max_sc).exp();
                        *sc = p;
                        sum_p += p;
                    }
                    let inv_sum = 1.0f32 / sum_p;

                    let head_out = &mut out_m[qh * hd..(qh + 1) * hd];
                    head_out.fill(0.0);
                    for (ai, &a_slot) in anc.iter().enumerate() {
                        let w = sc_slice[ai] * inv_sum;
                        let v_off = l_cache_off + usize::from(a_slot) * kv_dim + kv_head_off;
                        axpy_f32_scalar(head_out, w, &self.v_cache[v_off..v_off + hd]);
                    }
                }
            }

            for m in 0..bsz {
                quantize_act_row(
                    &self.attn_buf[m * d..(m + 1) * d],
                    &mut self.xq_buf.qs[m * d..(m + 1) * d],
                    &mut self.xq_buf.scales[m * d_blks..(m + 1) * d_blks],
                );
            }
            layer.attn_output.matvec_batch(
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.proj_buf[..bsz * d],
            );
            for i in 0..(bsz * d) {
                self.h_buf[i] += self.proj_buf[i];
            }

            for m in 0..bsz {
                rmsnorm(
                    &self.h_buf[m * d..(m + 1) * d],
                    &layer.ffn_norm,
                    lm.rms_eps,
                    &mut self.xn_buf[m * d..(m + 1) * d],
                );
                quantize_act_row(
                    &self.xn_buf[m * d..(m + 1) * d],
                    &mut self.xq_buf.qs[m * d..(m + 1) * d],
                    &mut self.xq_buf.scales[m * d_blks..(m + 1) * d_blks],
                );
            }
            layer.ffn_gate.matvec_batch(
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.gate_buf[..bsz * ff],
            );
            layer.ffn_up.matvec_batch(
                &self.xq_buf.qs[..bsz * d],
                &self.xq_buf.scales[..bsz * d_blks],
                bsz,
                &mut self.up_buf[..bsz * ff],
            );
            swiglu_in_place(&mut self.gate_buf[..bsz * ff], &self.up_buf[..bsz * ff]);
            for m in 0..bsz {
                quantize_act_row(
                    &self.gate_buf[m * ff..(m + 1) * ff],
                    &mut self.fq_buf.qs[m * ff..(m + 1) * ff],
                    &mut self.fq_buf.scales[m * ff_blks..(m + 1) * ff_blks],
                );
            }
            layer.ffn_down.matvec_batch(
                &self.fq_buf.qs[..bsz * ff],
                &self.fq_buf.scales[..bsz * ff_blks],
                bsz,
                &mut self.proj_buf[..bsz * d],
            );
            for i in 0..(bsz * d) {
                self.h_buf[i] += self.proj_buf[i];
            }
        }

        let n_lg = want_logits.iter().filter(|&&w| w).count();
        if n_lg == 0 {
            return;
        }
        self.logits_xq_buf.ensure_blocks(n_lg * d_blks);
        ensure_f32_len(&mut self.logits_out_buf, n_lg * lm.n_vocab);
        let norm_scratch = &mut self.xn_buf[..d];
        let mut lg_idx = 0usize;
        for (m, &want) in want_logits.iter().enumerate() {
            if want {
                rmsnorm(
                    &self.h_buf[m * d..(m + 1) * d],
                    &lm.output_norm,
                    lm.rms_eps,
                    norm_scratch,
                );
                quantize_act_row(
                    norm_scratch,
                    &mut self.logits_xq_buf.qs[lg_idx * d..(lg_idx + 1) * d],
                    &mut self.logits_xq_buf.scales[lg_idx * d_blks..(lg_idx + 1) * d_blks],
                );
                lg_idx += 1;
            }
        }

        lm.lm_head().matvec_batch(
            &self.logits_xq_buf.qs[..n_lg * d],
            &self.logits_xq_buf.scales[..n_lg * d_blks],
            n_lg,
            &mut self.logits_out_buf[..n_lg * lm.n_vocab],
        );

        let mut j = 0usize;
        for (m, &want) in want_logits.iter().enumerate() {
            if want {
                let lp_slot = self.alloc_lp_slot(slots[m], pinned_nodes) as usize;
                let src = &mut self.logits_out_buf[j * lm.n_vocab..(j + 1) * lm.n_vocab];
                log_softmax_in_place(src);
                self.lp_pool[lp_slot * lm.n_vocab..(lp_slot + 1) * lm.n_vocab].copy_from_slice(src);
                j += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal GGUF v2/v3 Binary Parser
// ---------------------------------------------------------------------------

enum MetaVal {
    U32(u32),
    F32(f32),
    Str(String),
}

struct TensorInfo {
    ne: [u64; 4],
    n_dims: u32,
    ggml_type: u32,
    abs_offset: usize,
}

struct ParsedGguf {
    kv: HashMap<String, MetaVal>,
    tokens: Option<Vec<String>>,
    token_types: Option<Vec<i32>>,
    tensors: HashMap<String, TensorInfo>,
}

impl ParsedGguf {
    fn get_str(&self, key: &str) -> Option<&str> {
        match self.kv.get(key) {
            Some(MetaVal::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn get_u32(&self, key: &str) -> Option<u32> {
        match self.kv.get(key) {
            Some(MetaVal::U32(v)) => Some(*v),
            _ => None,
        }
    }

    fn get_f32(&self, key: &str) -> Option<f32> {
        match self.kv.get(key) {
            Some(MetaVal::F32(v)) => Some(*v),
            _ => None,
        }
    }

    fn load_f32_vec(
        &self,
        bytes: &[u8],
        name: &str,
        expected_len: usize,
    ) -> Result<Vec<f32>, NeuralError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| NeuralError::MissingTensor(name.to_string()))?;
        let n_elem = (info.ne[0] as usize)
            .saturating_mul(info.ne[1] as usize)
            .saturating_mul(info.ne[2] as usize)
            .saturating_mul(info.ne[3] as usize);
        if n_elem != expected_len {
            return Err(NeuralError::InvalidGguf("1D norm tensor shape mismatch"));
        }
        match info.ggml_type {
            GGML_TYPE_F32 => {
                let byte_len = expected_len
                    .checked_mul(4)
                    .ok_or(NeuralError::InvalidGguf("F32 tensor byte length overflow"))?;
                let end = info
                    .abs_offset
                    .checked_add(byte_len)
                    .ok_or(NeuralError::InvalidGguf("F32 tensor offset overflow"))?;
                let raw = bytes
                    .get(info.abs_offset..end)
                    .ok_or(NeuralError::InvalidGguf("F32 tensor out of file bounds"))?;
                Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect())
            }
            GGML_TYPE_F16 => {
                let byte_len = expected_len
                    .checked_mul(2)
                    .ok_or(NeuralError::InvalidGguf("F16 tensor byte length overflow"))?;
                let end = info
                    .abs_offset
                    .checked_add(byte_len)
                    .ok_or(NeuralError::InvalidGguf("F16 tensor offset overflow"))?;
                let raw = bytes
                    .get(info.abs_offset..end)
                    .ok_or(NeuralError::InvalidGguf("F16 tensor out of file bounds"))?;
                Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(|c| f16_to_f32(u16::from_le_bytes(c)))
                    .collect())
            }
            other => Err(NeuralError::UnsupportedTensorType {
                name: name.to_string(),
                ggml_type: other,
            }),
        }
    }

    fn load_q8_matrix(
        &self,
        bytes: &[u8],
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Q8Matrix, NeuralError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| NeuralError::MissingTensor(name.to_string()))?;
        if info.n_dims < 2
            || info.ne[0] as usize != expected_cols
            || info.ne[1] as usize != expected_rows
        {
            return Err(NeuralError::InvalidGguf("2D matrix tensor shape mismatch"));
        }

        match info.ggml_type {
            GGML_TYPE_Q8_0 => {
                let n_blocks = expected_rows
                    .checked_mul(expected_cols / Q8_BLOCK_LEN)
                    .ok_or(NeuralError::InvalidGguf("Q8_0 block count overflow"))?;
                let byte_len = n_blocks
                    .checked_mul(34)
                    .ok_or(NeuralError::InvalidGguf("Q8_0 byte length overflow"))?;
                let end = info
                    .abs_offset
                    .checked_add(byte_len)
                    .ok_or(NeuralError::InvalidGguf("Q8_0 tensor offset overflow"))?;
                let raw = bytes
                    .get(info.abs_offset..end)
                    .ok_or(NeuralError::InvalidGguf("Q8_0 tensor out of file bounds"))?;
                Q8Matrix::from_q8_0_raw(expected_rows, expected_cols, raw)
            }
            GGML_TYPE_F16 => {
                let row_bytes = expected_cols
                    .checked_mul(2)
                    .ok_or(NeuralError::InvalidGguf("F16 row byte length overflow"))?;
                let byte_len = expected_rows
                    .checked_mul(row_bytes)
                    .ok_or(NeuralError::InvalidGguf("F16 matrix byte length overflow"))?;
                let end = info
                    .abs_offset
                    .checked_add(byte_len)
                    .ok_or(NeuralError::InvalidGguf("F16 matrix offset overflow"))?;
                let raw = bytes
                    .get(info.abs_offset..end)
                    .ok_or(NeuralError::InvalidGguf("F16 matrix out of file bounds"))?;
                Q8Matrix::from_f32_blocks(expected_rows, expected_cols, |r, dst| {
                    let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                    for (o, &c) in dst.iter_mut().zip(slice.as_chunks::<2>().0.iter()) {
                        *o = f16_to_f32(u16::from_le_bytes(c));
                    }
                    Ok(())
                })
            }
            GGML_TYPE_F32 => {
                let row_bytes = expected_cols
                    .checked_mul(4)
                    .ok_or(NeuralError::InvalidGguf("F32 row byte length overflow"))?;
                let byte_len = expected_rows
                    .checked_mul(row_bytes)
                    .ok_or(NeuralError::InvalidGguf("F32 matrix byte length overflow"))?;
                let end = info
                    .abs_offset
                    .checked_add(byte_len)
                    .ok_or(NeuralError::InvalidGguf("F32 matrix offset overflow"))?;
                let raw = bytes
                    .get(info.abs_offset..end)
                    .ok_or(NeuralError::InvalidGguf("F32 matrix out of file bounds"))?;
                Q8Matrix::from_f32_blocks(expected_rows, expected_cols, |r, dst| {
                    let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                    for (o, &c) in dst.iter_mut().zip(slice.as_chunks::<4>().0.iter()) {
                        *o = f32::from_le_bytes(c);
                    }
                    Ok(())
                })
            }
            GGML_TYPE_Q4_K => {
                if !expected_cols.is_multiple_of(QK_K) {
                    return Err(NeuralError::InvalidGguf("Q4_K cols not divisible by 256"));
                }
                let sb_per_row = expected_cols / QK_K;
                let row_bytes = sb_per_row
                    .checked_mul(144)
                    .ok_or(NeuralError::InvalidGguf("Q4_K row byte length overflow"))?;
                let byte_len = expected_rows
                    .checked_mul(row_bytes)
                    .ok_or(NeuralError::InvalidGguf("Q4_K matrix byte length overflow"))?;
                let end = info
                    .abs_offset
                    .checked_add(byte_len)
                    .ok_or(NeuralError::InvalidGguf("Q4_K matrix offset overflow"))?;
                let raw = bytes
                    .get(info.abs_offset..end)
                    .ok_or(NeuralError::InvalidGguf("Q4_K matrix out of file bounds"))?;
                Q8Matrix::from_f32_blocks(expected_rows, expected_cols, |r, dst| {
                    dequant_q4_k_row(&raw[r * row_bytes..(r + 1) * row_bytes], dst);
                    Ok(())
                })
            }
            GGML_TYPE_Q6_K => {
                if !expected_cols.is_multiple_of(QK_K) {
                    return Err(NeuralError::InvalidGguf("Q6_K cols not divisible by 256"));
                }
                let sb_per_row = expected_cols / QK_K;
                let row_bytes = sb_per_row
                    .checked_mul(210)
                    .ok_or(NeuralError::InvalidGguf("Q6_K row byte length overflow"))?;
                let byte_len = expected_rows
                    .checked_mul(row_bytes)
                    .ok_or(NeuralError::InvalidGguf("Q6_K matrix byte length overflow"))?;
                let end = info
                    .abs_offset
                    .checked_add(byte_len)
                    .ok_or(NeuralError::InvalidGguf("Q6_K matrix offset overflow"))?;
                let raw = bytes
                    .get(info.abs_offset..end)
                    .ok_or(NeuralError::InvalidGguf("Q6_K matrix out of file bounds"))?;
                Q8Matrix::from_f32_blocks(expected_rows, expected_cols, |r, dst| {
                    dequant_q6_k_row(&raw[r * row_bytes..(r + 1) * row_bytes], dst);
                    Ok(())
                })
            }
            other => Err(NeuralError::UnsupportedTensorType {
                name: name.to_string(),
                ggml_type: other,
            }),
        }
    }
}

fn dequant_q4_k_row(raw: &[u8], dst: &mut [f32]) {
    for (sb, out_sb) in raw
        .as_chunks::<144>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<QK_K>().0.iter_mut())
    {
        let d = f16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([sb[2], sb[3]]));
        let scales = &sb[4..16];
        let qs = &sb[16..144];

        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..4 {
            sc[j] = scales[j] & 0x3F;
            m[j] = scales[j + 4] & 0x3F;
            sc[j + 4] = (scales[j + 8] & 0x0F) | ((scales[j] >> 2) & 0x30);
            m[j + 4] = (scales[j + 8] >> 4) | ((scales[j + 4] >> 2) & 0x30);
        }

        for grp in 0..4 {
            let q_chunk = &qs[grp * 32..(grp + 1) * 32];
            let d0 = d * (sc[2 * grp] as f32);
            let m0 = dmin * (m[2 * grp] as f32);
            let d1 = d * (sc[2 * grp + 1] as f32);
            let m1 = dmin * (m[2 * grp + 1] as f32);
            let o_base = grp * 64;
            for l in 0..32 {
                out_sb[o_base + l] = d0 * ((q_chunk[l] & 0x0F) as f32) - m0;
                out_sb[o_base + 32 + l] = d1 * ((q_chunk[l] >> 4) as f32) - m1;
            }
        }
    }
}

fn dequant_q6_k_row(raw: &[u8], dst: &mut [f32]) {
    for (sb, out_sb) in raw
        .as_chunks::<210>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<QK_K>().0.iter_mut())
    {
        let ql = &sb[0..128];
        let qh = &sb[128..192];
        let scales = &sb[192..208];
        let d = f16_to_f32(u16::from_le_bytes([sb[208], sb[209]]));

        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let o_base = half * 128;

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i8 - 32;
                let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8 - 32;
                let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32;
                let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i8 - 32;

                out_sb[o_base + l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
                out_sb[o_base + l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
                out_sb[o_base + l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
                out_sb[o_base + l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], NeuralError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(NeuralError::InvalidGguf("unexpected EOF"))?;
        let s = self
            .data
            .get(self.pos..end)
            .ok_or(NeuralError::InvalidGguf("unexpected EOF"))?;
        self.pos = end;
        Ok(s)
    }

    fn read_u32(&mut self) -> Result<u32, NeuralError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, NeuralError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, NeuralError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, NeuralError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_str(&mut self) -> Result<String, NeuralError> {
        let len = self.read_u64()? as usize;
        if len > 16 * 1024 * 1024 {
            return Err(NeuralError::InvalidGguf("GGUF string too large"));
        }
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| NeuralError::InvalidGguf("invalid UTF-8 in GGUF string"))
    }

    fn skip_value(&mut self, vtype: u32, depth: usize) -> Result<(), NeuralError> {
        if depth > 4 {
            return Err(NeuralError::InvalidGguf("GGUF nested array too deep"));
        }
        match vtype {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4..=6 => {
                self.take(4)?;
            }
            10..=12 => {
                self.take(8)?;
            }
            8 => {
                let len = self.read_u64()? as usize;
                self.take(len)?;
            }
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                if count > 4 * 1024 * 1024 {
                    return Err(NeuralError::InvalidGguf("GGUF array count too large"));
                }
                for _ in 0..count {
                    self.skip_value(elem_type, depth + 1)?;
                }
            }
            _ => return Err(NeuralError::InvalidGguf("unknown GGUF metadata value type")),
        }
        Ok(())
    }
}

fn parse_gguf(bytes: &[u8]) -> Result<ParsedGguf, NeuralError> {
    let mut cur = ByteCursor {
        data: bytes,
        pos: 0,
    };
    if cur.take(4)? != GGUF_MAGIC {
        return Err(NeuralError::InvalidGguf("bad GGUF magic"));
    }
    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        return Err(NeuralError::InvalidGguf("unsupported GGUF version"));
    }
    let n_tensors = cur.read_u64()? as usize;
    let n_kv = cur.read_u64()? as usize;
    if n_tensors > 65536 || n_kv > 65536 {
        return Err(NeuralError::InvalidGguf("excessive GGUF header count"));
    }

    let mut kv = HashMap::new();
    let mut tokens = None;
    let mut token_types = None;

    for _ in 0..n_kv {
        let key = cur.read_str()?;
        let vtype = cur.read_u32()?;
        if key == "tokenizer.ggml.tokens" && vtype == 9 {
            let elem_type = cur.read_u32()?;
            if elem_type != 8 {
                return Err(NeuralError::InvalidGguf(
                    "tokenizer.ggml.tokens must be string array",
                ));
            }
            let count = cur.read_u64()? as usize;
            if count > 262_144 {
                return Err(NeuralError::InvalidGguf("vocab array too large"));
            }
            let mut arr = Vec::with_capacity(count);
            for _ in 0..count {
                arr.push(cur.read_str()?);
            }
            tokens = Some(arr);
        } else if key == "tokenizer.ggml.token_type" && vtype == 9 {
            let elem_type = cur.read_u32()?;
            let count = cur.read_u64()? as usize;
            if elem_type == 5 && count <= 262_144 {
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    arr.push(cur.read_i32()?);
                }
                token_types = Some(arr);
            } else {
                for _ in 0..count {
                    cur.skip_value(elem_type, 1)?;
                }
            }
        } else {
            match vtype {
                4 => {
                    kv.insert(key, MetaVal::U32(cur.read_u32()?));
                }
                5 => {
                    let v = cur.read_i32()?;
                    if v >= 0 {
                        kv.insert(key, MetaVal::U32(v as u32));
                    }
                }
                6 => {
                    kv.insert(key, MetaVal::F32(cur.read_f32()?));
                }
                8 => {
                    kv.insert(key, MetaVal::Str(cur.read_str()?));
                }
                _ => cur.skip_value(vtype, 0)?,
            }
        }
    }

    let alignment = match kv.get("general.alignment") {
        Some(MetaVal::U32(a)) if *a > 0 && a.is_power_of_two() => *a as usize,
        _ => 32usize,
    };

    let mut raw_tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = cur.read_str()?;
        let n_dims = cur.read_u32()?;
        if n_dims == 0 || n_dims > 4 {
            return Err(NeuralError::InvalidGguf("tensor n_dims out of 1..=4"));
        }
        let mut ne = [1u64; 4];
        for slot in ne.iter_mut().take(n_dims as usize) {
            *slot = cur.read_u64()?;
        }
        let ggml_type = cur.read_u32()?;
        let rel_off = cur.read_u64()? as usize;
        raw_tensors.push((name, n_dims, ne, ggml_type, rel_off));
    }

    let data_offset = (cur.pos + (alignment - 1)) & !(alignment - 1);
    let mut tensors = HashMap::with_capacity(n_tensors);
    for (name, n_dims, ne, ggml_type, rel_off) in raw_tensors {
        let abs_offset = data_offset
            .checked_add(rel_off)
            .ok_or(NeuralError::InvalidGguf("tensor offset overflow"))?;
        if abs_offset > bytes.len() {
            return Err(NeuralError::InvalidGguf("tensor offset beyond EOF"));
        }
        tensors.insert(
            name,
            TensorInfo {
                ne,
                n_dims,
                ggml_type,
                abs_offset,
            },
        );
    }

    Ok(ParsedGguf {
        kv,
        tokens,
        token_types,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_and_scalar_q8_kernel_match_including_i8_min_corner() {
        let rows = 4usize;
        let cols = 64usize;
        let nb = cols / Q8_BLOCK_LEN;
        let scales = vec![0.125f32, 0.25, 0.5, 1.0, 0.75, 0.375, 0.0625, 0.5];
        let mut quants = vec![0i8; rows * cols];
        // Exercise extreme values including `-128` (`i8::MIN`) and `+127` (`i8::MAX`).
        for (i, q) in quants.iter_mut().enumerate() {
            *q = match i % 5 {
                0 => -128,
                1 => 127,
                2 => -63,
                3 => 42,
                _ => 0,
            };
        }
        let mat = Q8Matrix {
            rows,
            cols,
            blocks_per_row: nb,
            scales,
            quants,
        };

        let mut raw_x = vec![0.0f32; 5 * cols];
        for (i, v) in raw_x.iter_mut().enumerate() {
            *v = ((i as i32 * 17) % 51 - 25) as f32 * 0.4;
        }
        let mut xq_qs = vec![0i8; 5 * cols];
        let mut xq_sc = vec![0.0f32; 5 * nb];
        for b in 0..5 {
            quantize_act_row(
                &raw_x[b * cols..(b + 1) * cols],
                &mut xq_qs[b * cols..(b + 1) * cols],
                &mut xq_sc[b * nb..(b + 1) * nb],
            );
        }

        for batch in [1usize, 2, 3, 4, 5, 8, 11] {
            let mut out_simd = vec![0.0f32; batch * rows];
            let mut out_avx2 = vec![0.0f32; batch * rows];
            let mut out_ref = vec![0.0f32; batch * rows];
            let x_rep_qs: Vec<i8> = (0..batch * cols).map(|i| xq_qs[i % xq_qs.len()]).collect();
            let x_rep_sc: Vec<f32> = (0..batch * nb).map(|i| xq_sc[i % xq_sc.len()]).collect();
            mat.matvec_batch(&x_rep_qs, &x_rep_sc, batch, &mut out_simd);
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { mat.matvec_batch_avx2(&x_rep_qs, &x_rep_sc, batch, &mut out_avx2) };
            } else {
                out_avx2.copy_from_slice(&out_simd);
            }
            #[cfg(not(target_arch = "x86_64"))]
            out_avx2.copy_from_slice(&out_simd);
            mat.matvec_batch_scalar(&x_rep_qs, &x_rep_sc, batch, &mut out_ref);
            for i in 0..out_simd.len() {
                let diff = (out_simd[i] - out_ref[i]).abs().max((out_avx2[i] - out_ref[i]).abs());
                let tol = 1e-4 + 1e-5 * out_ref[i].abs();
                assert!(
                    diff <= tol,
                    "batch={batch} idx={i}: simd={} avx2={} vs ref={} (diff={diff}, tol={tol})",
                    out_simd[i],
                    out_avx2[i],
                    out_ref[i]
                );
            }
        }
    }

    fn f32_to_f16_simple(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp <= 112 {
            return sign;
        }
        if exp >= 143 {
            return sign | 0x7C00;
        }
        let h_exp = ((exp - 112) as u16) << 10;
        let h_mant = (mant >> 13) as u16;
        sign | h_exp | h_mant
    }

    fn build_synthetic_gguf(matrix_ggml_type: u32) -> Vec<u8> {
        let mut tokens: Vec<String> = vec![
            "<unk>".into(),
            "<s>".into(),
            "</s>".into(),
            "<pad>".into(),
        ];
        let mut types: Vec<i32> = vec![2, 3, 3, 3];
        for b in 0..=255u8 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(6);
        }
        for ch in ["\u{2581}", "我", "们", "你", "好", "任", "务", "人", "物"] {
            tokens.push(ch.into());
            types.push(1);
        }
        let n_vocab = tokens.len();
        let n_embd = 64usize;
        let n_ff = 64usize;
        let n_head = 2usize;
        let n_head_kv = 1usize;
        let head_dim = 32usize;
        let kv_dim = 32usize;

        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
            push_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, v);
        }
        fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
            push_str(buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let add_vec =
            |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, name: &str, len: usize| {
                let mut raw = Vec::with_capacity(len * 4);
                for i in 0..len {
                    let v = 0.8f32 + 0.05 * ((i % 7) as f32);
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                tensors.push((name.into(), vec![len as u64], GGML_TYPE_F32, raw));
            };
        let add_mat = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                       name: &str,
                       rows: usize,
                       cols: usize,
                       seed: usize| {
            let mut vals = vec![0.0f32; rows * cols];
            for (i, slot) in vals.iter_mut().enumerate() {
                let t = ((i * 13 + seed * 31) % 29) as f32 - 14.0;
                *slot = t * 0.03;
            }
            let raw = match matrix_ggml_type {
                GGML_TYPE_F16 => {
                    let mut b = Vec::with_capacity(vals.len() * 2);
                    for v in vals {
                        b.extend_from_slice(&f32_to_f16_simple(v).to_le_bytes());
                    }
                    b
                }
                GGML_TYPE_Q8_0 => {
                    let mut b = Vec::with_capacity((vals.len() / 32) * 34);
                    for chunk in vals.as_chunks::<32>().0 {
                        let max_a = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                        let d = if max_a > 0.0 { max_a / 127.0 } else { 0.0 };
                        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                        b.extend_from_slice(&f32_to_f16_simple(d).to_le_bytes());
                        for &v in chunk {
                            b.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                        }
                    }
                    b
                }
                _ => {
                    let mut b = Vec::with_capacity(vals.len() * 4);
                    for v in vals {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                    b
                }
            };
            tensors.push((name.into(), vec![cols as u64, rows as u64], matrix_ggml_type, raw));
        };

        add_mat(&mut tensors, "token_embd.weight", n_vocab, n_embd, 1);
        add_vec(&mut tensors, "output_norm.weight", n_embd);
        add_vec(&mut tensors, "blk.0.attn_norm.weight", n_embd);
        add_mat(&mut tensors, "blk.0.attn_q.weight", n_embd, n_embd, 2);
        add_mat(&mut tensors, "blk.0.attn_k.weight", kv_dim, n_embd, 3);
        add_mat(&mut tensors, "blk.0.attn_v.weight", kv_dim, n_embd, 4);
        add_vec(&mut tensors, "blk.0.attn_q_norm.weight", head_dim);
        add_vec(&mut tensors, "blk.0.attn_k_norm.weight", head_dim);
        add_mat(&mut tensors, "blk.0.attn_output.weight", n_embd, n_embd, 5);
        add_vec(&mut tensors, "blk.0.ffn_norm.weight", n_embd);
        add_mat(&mut tensors, "blk.0.ffn_gate.weight", n_ff, n_embd, 6);
        add_mat(&mut tensors, "blk.0.ffn_up.weight", n_ff, n_embd, 7);
        add_mat(&mut tensors, "blk.0.ffn_down.weight", n_embd, n_ff, 8);

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&14u64.to_le_bytes());

        push_kv_str(&mut out, "general.architecture", "qwen3");
        push_kv_u32(&mut out, "qwen3.block_count", 1);
        push_kv_u32(&mut out, "qwen3.embedding_length", n_embd as u32);
        push_kv_u32(&mut out, "qwen3.feed_forward_length", n_ff as u32);
        push_kv_u32(&mut out, "qwen3.attention.head_count", n_head as u32);
        push_kv_u32(&mut out, "qwen3.attention.head_count_kv", n_head_kv as u32);
        push_kv_u32(&mut out, "qwen3.attention.key_length", head_dim as u32);
        push_kv_u32(&mut out, "qwen3.context_length", 128);
        push_kv_f32(&mut out, "qwen3.rope.freq_base", 10_000.0);
        push_kv_f32(&mut out, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        push_kv_u32(&mut out, "tokenizer.ggml.bos_token_id", 1);
        push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 2);

        push_str(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            push_str(&mut out, t);
        }

        push_str(&mut out, "tokenizer.ggml.token_type");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&(types.len() as u64).to_le_bytes());
        for &ty in &types {
            out.extend_from_slice(&ty.to_le_bytes());
        }

        let mut data_blob = Vec::new();
        for (name, dims, gtype, raw) in &tensors {
            while !data_blob.len().is_multiple_of(32) {
                data_blob.push(0);
            }
            let rel_off = data_blob.len() as u64;
            data_blob.extend_from_slice(raw);

            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&gtype.to_le_bytes());
            out.extend_from_slice(&rel_off.to_le_bytes());
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.extend_from_slice(&data_blob);
        out
    }

    #[test]
    fn gguf_v3_f32_f16_q8_loading_tokenizer_and_corruption_rejection() {
        for gtype in [GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0] {
            let bytes = build_synthetic_gguf(gtype);
            let lm = NeuralLm::from_bytes(&bytes).expect("valid synthetic GGUF must load");
            assert_eq!(lm.num_layers(), 1);
            assert_eq!(lm.hidden_size(), 64);

            // `\u{2581}` maps BOTH ASCII `' '` and literal `U+2581` to the exact same single BMP token,
            // `"我们"` maps to 2 BMP tokens, and non-BMP `"😀"` encodes via 4 `<0xXX>` byte tokens.
            assert_eq!(lm.encode(" ").len(), 1);
            assert_eq!(lm.encode("\u{2581}"), lm.encode(" "));
            assert_eq!(lm.encode("我们").len(), 2);
            assert_eq!(lm.encode("😀").len(), 4);
        }

        // Corrupt magic and truncated files must fail cleanly without panicking.
        assert!(NeuralLm::from_bytes(b"NOT_GGUF_DATA").is_err());
        let valid = build_synthetic_gguf(GGML_TYPE_Q8_0);
        assert!(NeuralLm::from_bytes(&valid[..64]).is_err());
    }

    #[test]
    fn prefix_trie_tree_batched_matches_sequential_cache_evaluation() {
        let bytes = build_synthetic_gguf(GGML_TYPE_Q8_0);
        let lm = NeuralLm::from_bytes(&bytes).unwrap();
        let ctx = lm.encode("你好 ");
        let s1 = lm.encode("我们任务");
        let s2 = lm.encode("我们人物");
        let s3 = lm.encode("你");
        let s4 = lm.encode("你们好");

        // Evaluate all 4 branching sequences in one Prefix-Trie batch (then repeat with warm cache).
        let mut batched_cache = NeuralKvCache::default();
        let root = batched_cache.prepare_context(&lm, &ctx);
        let seqs = [s1.as_slice(), s2.as_slice(), s3.as_slice(), s4.as_slice()];
        let scores_cold = batched_cache.score_sequences_tree_batched(&lm, root, &seqs);
        let scores_warm = batched_cache.score_sequences_tree_batched(&lm, root, &seqs);

        // Compare each sequence against an independent fresh cache advancing 1 token at a time.
        for (idx, seq) in seqs.iter().enumerate() {
            let mut single_cache = NeuralKvCache::default();
            let mut full = ctx.clone();
            let mut expected = 0.0f32;
            for &tok in *seq {
                let tip = single_cache.prepare_context(&lm, &full);
                expected += single_cache.log_probs(tip)[usize::from(tok)];
                full.push(tok);
            }
            assert!(
                (scores_cold[idx] - expected).abs() < 1e-4,
                "seq {idx} cold tree-batched={} vs sequential={expected}",
                scores_cold[idx]
            );
            assert!(
                (scores_warm[idx] - expected).abs() < 1e-5,
                "seq {idx} warm tree-batched={} vs sequential={expected}",
                scores_warm[idx]
            );
        }
    }

    #[test]
    fn dequant_q4_k_and_q6_k_match_reference_bit_unpacking() {
        // 1. Q4_K: 144-byte superblock -> 256 f32 elements (`d = 0.5`, `dmin = 0.25`,
        //    8 sub-blocks with packed 6-bit scales & mins including high 2 bits in `scales[8..12]`).
        let mut raw_q4 = [0u8; 144];
        raw_q4[0..2].copy_from_slice(&f32_to_f16_simple(0.5).to_le_bytes());
        raw_q4[2..4].copy_from_slice(&f32_to_f16_simple(0.25).to_le_bytes());
        // Sub-block 0: sc=3, m=2; Sub-block 4 (uses high bits!): sc = 0x25 (37), m = 0x13 (19).
        raw_q4[4] = 3 | ((0x25 & 0x30) << 2);
        raw_q4[8] = 2 | ((0x13 & 0x30) << 2);
        raw_q4[12] = (0x25 & 0x0F) | ((0x13 & 0x0F) << 4);
        // Set nibble values in `qs` (`16..144`): grp 0 (`l=0`: low=7, high=11), grp 2 (`l=0`: low=9, high=5).
        raw_q4[16] = 7 | (11 << 4);
        raw_q4[16 + 64] = 9 | (5 << 4);

        let mut out_q4 = [0.0f32; QK_K];
        dequant_q4_k_row(&raw_q4, &mut out_q4);
        // Sub-block 0 (`o_base=0, l=0`): `0.5 * 3 * 7 - 0.25 * 2 = 10.5 - 0.5 = 10.0`.
        assert!((out_q4[0] - 10.0).abs() < 1e-5, "got {}", out_q4[0]);
        // Sub-block 4 (`grp=2, o_base=128, l=0`): `0.5 * 37 * 9 - 0.25 * 19 = 166.5 - 4.75 = 161.75`.
        assert!((out_q4[128] - 161.75).abs() < 1e-5, "got {}", out_q4[128]);

        // 2. Q6_K: 210-byte superblock -> 256 f32 elements (`ql[128]`, `qh[64]`, `scales[16]`, `d=0.5`).
        let mut raw_q6 = [0u8; 210];
        // `half=0, l=0`: q1 low4 = 5, q3 low4 = 12 (`ql[0] = 5 | (12 << 4)`),
        // `qh[0]`: q1 hi2 = 2 (`(2<<4) | 5 = 37 -> 37 - 32 = +5`), q3 hi2 = 0 (`12 - 32 = -20`).
        raw_q6[0] = 5 | (12 << 4);
        raw_q6[128] = 0b00_00_00_10;
        raw_q6[192] = 3u8; // scale[0] = +3
        raw_q6[192 + 4] = (-2i8) as u8; // scale[4] = -2
        raw_q6[208..210].copy_from_slice(&f32_to_f16_simple(0.5).to_le_bytes());

        let mut out_q6 = [0.0f32; QK_K];
        dequant_q6_k_row(&raw_q6, &mut out_q6);
        // `out_q6[0]` (`q1 = +5, sc = +3, d = 0.5`): `0.5 * 3 * 5 = 7.5`.
        assert!((out_q6[0] - 7.5).abs() < 1e-5, "got {}", out_q6[0]);
        // `out_q6[64]` (`q3 = -20, sc = -2, d = 0.5`): `0.5 * (-2) * (-20) = 20.0`.
        assert!((out_q6[64] - 20.0).abs() < 1e-5, "got {}", out_q6[64]);
    }

    #[test]
    fn fast_swiglu_log_softmax_long_sequence_and_cache_overflow_with_context() {
        // 1. Verify vectorized `log_softmax_in_place` & `swiglu_in_place` match scalar reference.
        let mut logits: Vec<f32> = (0..517).map(|i| (i as f32) * 0.13 - 35.0).collect();
        let mut ref_logits = logits.clone();
        log_softmax_in_place(&mut logits);
        log_softmax_scalar(&mut ref_logits);
        for (a, b) in logits.iter().zip(&ref_logits) {
            assert!((a - b).abs() < 1e-5, "log_softmax mismatch: {a} vs {b}");
        }

        // Full 10,240-vocab adversarial tail (`[0.0, -18.5, ..., -18.5]`) must conserve exact
        // partition mass `sum(exp(lp)) == 1.0` on both SIMD and scalar paths.
        let mut tail_simd = vec![-18.5f32; 10_240];
        tail_simd[0] = 0.0;
        let mut tail_scalar = tail_simd.clone();
        log_softmax_in_place(&mut tail_simd);
        log_softmax_scalar(&mut tail_scalar);
        let sum_simd: f64 = tail_simd.iter().map(|&x| f64::from(x).exp()).sum();
        let sum_scalar: f64 = tail_scalar.iter().map(|&x| f64::from(x).exp()).sum();
        assert!((sum_simd - 1.0).abs() < 3e-6, "simd partition sum={sum_simd}");
        assert!((sum_scalar - 1.0).abs() < 3e-6, "scalar partition sum={sum_scalar}");

        let mut gate: Vec<f32> = (0..67).map(|i| (i as f32) * 0.3 - 10.0).collect();
        let up: Vec<f32> = (0..67).map(|i| (i as f32) * 0.05 - 1.5).collect();
        let expected_swiglu: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        swiglu_in_place(&mut gate, &up);
        for (a, b) in gate.iter().zip(&expected_swiglu) {
            assert!((a - b).abs() < 1e-5, "swiglu mismatch: {a} vs {b}");
        }

        // 2. Exercise `seq.len() = 360 > MAX_LOGPROB_SLOTS (320)` AND fill > MAX_CACHE_NODES (2048)
        //    with non-empty `context` (`root_node > 0`) to prove zero panic and exact score parity.
        let bytes = build_synthetic_gguf(GGML_TYPE_Q8_0);
        let lm = NeuralLm::from_bytes(&bytes).unwrap();
        let ctx = lm.encode("你好我们");
        let mut cache = NeuralKvCache::default();

        // Fill cache across > 2,400 distinct nodes to force eviction/reset while `ctx` is non-empty.
        for k in 0..80u16 {
            let branch: Vec<u16> = (0..35).map(|j| 4 + ((k * 7 + j * 13) % 250)).collect();
            let _ = cache.score_sequences_with_context(&lm, &ctx, &[branch.as_slice()], |_, _, _| {});
        }

        let long_seq: Vec<u16> = (0..360).map(|i| 4 + ((i * 11) % 250) as u16).collect();
        let root = cache.prepare_context(&lm, &ctx);
        let batched = cache.score_sequences_tree_batched(&lm, root, &[long_seq.as_slice()])[0];

        let mut fresh = NeuralKvCache::default();
        let fresh_root = fresh.prepare_context(&lm, &ctx);
        let fresh_sc = fresh.score_sequences_tree_batched(&lm, fresh_root, &[long_seq.as_slice()])[0];
        assert!(
            (batched - fresh_sc).abs() < 1e-3,
            "overflow + >128-token score mismatch: {batched} vs {fresh_sc}"
        );

        // 3. Also exercise a single sequence exceeding `MAX_CACHE_NODES` (`1200 > 1024`) to prove
        //    sliding-window continuation terminates cleanly with finite log-probability.
        let ultra_long: Vec<u16> = (0..1200).map(|i| 4 + ((i * 17) % 250) as u16).collect();
        let mut ultra_sum = 0.0f32;
        let mut ultra_cnt = 0usize;
        let tip =
            cache.score_sequences_with_context(&lm, &ctx, &[ultra_long.as_slice()], |_, _, lp| {
                ultra_sum += lp;
                ultra_cnt += 1;
            });
        assert_eq!(ultra_cnt, 1200);
        assert!(ultra_sum.is_finite());
        assert!(cache.has_log_probs(tip));

        // 4. Exercise 40 hot-cache prefix nodes (`has_log_probs == true`) + 96 new frontier nodes
        //    (`1 + 40 + 96 = 137 > MAX_LOGPROB_SLOTS = 128`) in one `score_sequences_with_context`
        //    call to prove `CHUNK_LP_BUDGET` + `chunk_lp_pinned` prevent intra-chunk self-eviction.
        let mut hot_cache = NeuralKvCache::new();
        let warm_prefixes: Vec<Vec<u16>> = (0..40u16).map(|k| vec![4 + k, 60 + k]).collect();
        let warm_refs: Vec<&[u16]> = warm_prefixes.iter().map(Vec::as_slice).collect();
        let _ = hot_cache.score_sequences_with_context(&lm, &ctx, &warm_refs, |_, _, _| {});

        let extended: Vec<Vec<u16>> = (0..40u16)
            .map(|k| {
                vec![
                    4 + k,
                    60 + k,
                    120 + (k % 80),
                    140 + (k % 80),
                    160 + (k % 80),
                    180 + (k % 70),
                ]
            })
            .collect();
        let ext_refs: Vec<&[u16]> = extended.iter().map(Vec::as_slice).collect();
        let mut ext_scores = vec![0.0f32; extended.len()];
        let _ = hot_cache.score_sequences_with_context(&lm, &ctx, &ext_refs, |si, _, lp| {
            ext_scores[si] += lp;
        });
        for sc in ext_scores {
            assert!(sc.is_finite());
        }

        // 5. Exact IEEE-754 bit-determinism (`f32::to_bits`) across batch sizes `1`, `2`, `3`
        //    and `score_sequences_from_offsets` partial-cache resumption.
        let seq_a = [10u16, 21, 32, 43];
        let seq_b = [15u16, 26, 37, 48];
        let seq_c = [19u16, 30, 41, 52];

        let mut c_single = NeuralKvCache::new();
        let mut lp_single = [0.0f32; 4];
        let _ = c_single.score_sequences_with_context(&lm, &ctx, &[&seq_a], |_, pos, lp| {
            lp_single[pos] = lp;
        });

        let mut c_even = NeuralKvCache::new();
        let mut lp_even_a = [0.0f32; 4];
        let _ = c_even.score_sequences_with_context(&lm, &ctx, &[&seq_a, &seq_b], |si, pos, lp| {
            if si == 0 {
                lp_even_a[pos] = lp;
            }
        });

        let mut c_odd = NeuralKvCache::new();
        let mut lp_odd_c = [0.0f32; 4];
        let _ =
            c_odd.score_sequences_with_context(&lm, &ctx, &[&seq_b, &seq_a, &seq_c], |si, pos, lp| {
                if si == 2 {
                    lp_odd_c[pos] = lp;
                }
            });
        let mut c_single_c = NeuralKvCache::new();
        let mut lp_single_c = [0.0f32; 4];
        let _ = c_single_c.score_sequences_with_context(&lm, &ctx, &[&seq_c], |_, pos, lp| {
            lp_single_c[pos] = lp;
        });

        for pos in 0..4 {
            assert_eq!(
                lp_single[pos].to_bits(),
                lp_even_a[pos].to_bits(),
                "batch=1 vs batch=2 bit mismatch at pos={pos}: {} vs {}",
                lp_single[pos],
                lp_even_a[pos]
            );
            assert_eq!(
                lp_single_c[pos].to_bits(),
                lp_odd_c[pos].to_bits(),
                "batch=1 vs batch=3 odd-remainder bit mismatch at pos={pos}: {} vs {}",
                lp_single_c[pos],
                lp_odd_c[pos]
            );
        }

        let mut lp_offset_a = [0.0f32; 4];
        let _ = c_odd.score_sequences_from_offsets(
            &lm,
            &ctx,
            &[&seq_a],
            Some(&[2]),
            |_, pos, dist| {
                lp_offset_a[pos] = dist[usize::from(seq_a[pos])];
            },
        );
        assert_eq!(lp_offset_a[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(lp_offset_a[1].to_bits(), 0.0f32.to_bits());
        assert_eq!(lp_offset_a[2].to_bits(), lp_single[2].to_bits());
        assert_eq!(lp_offset_a[3].to_bits(), lp_single[3].to_bits());
    }
}
