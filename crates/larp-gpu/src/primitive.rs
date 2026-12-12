//! Console primitive types the host lacks. A rectangle list gives three
//! corners per rectangle, the second the one between the other two, and
//! the hardware adds the fourth at `v0 + v2 - v1` (the title's
//! full-screen rectangles come as top left, bottom left, bottom right); on
//! the host each rectangle becomes two triangles, with the fourth vertex
//! made from the other three on the CPU.
//!
//! shortcut: the fourth vertex is computed from vertex inputs, not from
//! vertex shader outputs as the hardware does; that is the same for vertex
//! shaders linear in their inputs (blits, 2D quads). Inputs in formats
//! [`components`] does not know keep the first vertex's value, and so do
//! components past the end of the vertex (an element that reaches into the
//! next one, which the layout allows).
//!
//! A pipeline the title makes for rectangles completes them on the GPU
//! instead, in a geometry stage (`larp_shader::emit::rect_list_gs`):
//! from the vertex shader's outputs, whichever vertex the corner is, for
//! direct, indexed and indirect draws alike. This expansion is what is
//! left for a pipeline that could not get that stage.

/// Expands `rects` rectangles of `stride`-byte vertices from `src` into six
/// vertices each in `dst`: `(v0, v1, v2)` and `(v0, v2, v3)`, so both
/// triangles turn the same way. `elements` are (byte offset, format).
pub(crate) fn expand_rects(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    elements: impl Iterator<Item = (u32, u32)> + Clone,
) {
    for (rect, out) in src
        .chunks_exact(3 * stride)
        .zip(dst.chunks_exact_mut(6 * stride))
    {
        let v = |i: usize| &rect[i * stride..(i + 1) * stride];
        for (slot, i) in [0, 1, 2, 0, 2].into_iter().enumerate() {
            out[slot * stride..(slot + 1) * stride].copy_from_slice(v(i));
        }
        let fourth = &mut out[5 * stride..];
        fourth.copy_from_slice(v(0));
        for (offset, format) in elements.clone() {
            let at = offset as usize;
            let Some((n, kind)) = components(format) else {
                continue;
            };
            // Only the components inside the vertex: the rest belong to the
            // next one.
            let inside = stride.saturating_sub(at) / kind.bytes();
            for c in 0..n.min(inside) {
                let get = |i: usize| kind.read(&v(i)[at..], c);
                let value = get(0) + get(2) - get(1);
                kind.write(&mut fourth[at..], c, value);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    F32,
    F16,
    Unorm8,
    Unorm16,
}

/// Component count and kind of the vertex formats rectangles use.
fn components(format: u32) -> Option<(usize, Kind)> {
    Some(match format {
        2 => (4, Kind::F32),
        6 => (3, Kind::F32),
        16 => (2, Kind::F32),
        41 => (1, Kind::F32),
        10 => (4, Kind::F16),
        34 => (2, Kind::F16),
        54 => (1, Kind::F16),
        11 => (4, Kind::Unorm16),
        35 => (2, Kind::Unorm16),
        28 | 29 | 87 | 91 => (4, Kind::Unorm8),
        _ => return None,
    })
}

impl Kind {
    fn bytes(self) -> usize {
        match self {
            Kind::F32 => 4,
            Kind::F16 | Kind::Unorm16 => 2,
            Kind::Unorm8 => 1,
        }
    }

    fn read(self, at: &[u8], c: usize) -> f32 {
        let b = &at[c * self.bytes()..];
        match self {
            Kind::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Kind::F16 => half_to_f32(u16::from_le_bytes([b[0], b[1]])),
            Kind::Unorm16 => f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0,
            Kind::Unorm8 => f32::from(b[0]) / 255.0,
        }
    }

    fn write(self, at: &mut [u8], c: usize, v: f32) {
        let n = self.bytes();
        let b = &mut at[c * n..(c + 1) * n];
        match self {
            Kind::F32 => b.copy_from_slice(&v.to_le_bytes()),
            Kind::F16 => b.copy_from_slice(&f32_to_half(v).to_le_bytes()),
            Kind::Unorm16 => {
                b.copy_from_slice(&((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes())
            }
            Kind::Unorm8 => b[0] = (v.clamp(0.0, 1.0) * 255.0).round() as u8,
        }
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        // Subnormal: scale the mantissa.
        (0, m) => {
            let v = m as f32 * 2f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        (31, m) => sign | 0x7f80_0000 | m << 13,
        (e, m) => sign | (e + 112) << 23 | m << 13,
    };
    f32::from_bits(bits)
}

fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x7f_ffff;
    // A NaN stays a NaN, made quiet: the payload's top bits are kept, and
    // the quiet bit stands in for one whose bits would all be narrowed away
    // (which would leave infinity's encoding).
    if v.is_nan() {
        return sign | 0x7e00 | (man >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00; // infinity, or too large for a half
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // below half the smallest subnormal: zero
        }
        // Half subnormals are `m * 2^-24`. An f32 in this range is still
        // normal (exponent field >= 1), so its significand has the implicit
        // leading 1; shift it into the half mantissa, rounding to even.
        let sig = (1u32 << 23) | man;
        let shift = (14 - exp) as u32;
        let halfway = 1u32 << (shift - 1);
        let q = sig >> shift;
        let r = sig & ((1u32 << shift) - 1);
        let m = q + u32::from(r > halfway || (r == halfway && (q & 1) != 0));
        return sign | m as u16;
    }
    // Rounded to nearest, ties to an even mantissa: a carry out of the
    // mantissa is added into the exponent (`2 - 2^-12` is 2.0); at most it
    // reaches infinity, 0x7c00.
    let half = (exp as u32) << 10;
    let q = man >> 13;
    let r = man & 0x1fff;
    let rounded = q + u32::from(r > 0x1000 || (r == 0x1000 && (q & 1) != 0));
    sign | (half + rounded) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The f32 one step further from zero, and one step nearer to it.
    fn away(v: f32) -> f32 {
        f32::from_bits(v.to_bits() + 1)
    }
    fn toward(v: f32) -> f32 {
        f32::from_bits(v.to_bits() - 1)
    }

    /// The half nearest `v` (not a NaN), ties to an even mantissa, found by
    /// searching the halves instead of by moving bits: what `f32_to_half`
    /// is held to.
    fn nearest_half(v: f32) -> u16 {
        let sign = ((v.to_bits() >> 16) & 0x8000) as u16;
        let mag = f64::from(v.abs());
        // Halves grow with their encoding. Infinity stands at 2^16, the
        // value its encoding would have as a number, which is where
        // rounding puts it: past halfway to it, a value overflows.
        let value = |h: u16| {
            if h == 0x7c00 {
                65536.0
            } else {
                f64::from(half_to_f32(h))
            }
        };
        let (mut lo, mut hi) = (0u16, 0x7c00u16);
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if value(mid) <= mag {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        if lo == 0x7c00 {
            return sign | 0x7c00;
        }
        let (below, above) = (mag - value(lo), value(lo + 1) - mag);
        let up = above < below || (above == below && lo & 1 != 0);
        sign | (lo + u16::from(up))
    }

    #[test]
    fn halves_convert_exactly_where_they_can() {
        for (v, h) in [
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-1.0, 0xbc00),
            (1.5, 0x3e00),
            (-2.0, 0xc000),
            // The largest half.
            (65504.0, 0x7bff),
            (-65504.0, 0xfbff),
            // The smallest normal half, then the smallest and the largest
            // subnormal ones.
            (2f32.powi(-14), 0x0400),
            (2f32.powi(-24), 0x0001),
            (-2f32.powi(-24), 0x8001),
            (1023.0 * 2f32.powi(-24), 0x03ff),
            (f32::INFINITY, 0x7c00),
            (f32::NEG_INFINITY, 0xfc00),
        ] {
            assert_eq!(f32_to_half(v), h, "{v:e}");
            assert_eq!(half_to_f32(h).to_bits(), v.to_bits(), "{h:#06x}");
        }
    }

    /// Every half but a signaling NaN comes back as it was; a signaling
    /// NaN comes back quiet, with its sign and payload.
    #[test]
    fn every_half_survives_the_round_trip() {
        for h in 0..=u16::MAX {
            let nan = h & 0x7c00 == 0x7c00 && h & 0x03ff != 0;
            let back = f32_to_half(half_to_f32(h));
            assert_eq!(back, if nan { h | 0x0200 } else { h }, "{h:#06x}");
        }
    }

    /// A NaN used to come out as infinity (its exponent alone was looked
    /// at), which a shader then takes for a number.
    #[test]
    fn nans_stay_quiet_nans() {
        for (bits, h) in [
            // The default quiet NaN, then one with every payload bit.
            (0x7fc0_0000_u32, 0x7e00_u16),
            (0xffc0_0000, 0xfe00),
            (0x7fff_ffff, 0x7fff),
            (0xffff_ffff, 0xffff),
            // Signaling, with its payload in the bits that are kept.
            (0x7fa0_0000, 0x7f00),
            // Signaling, with a payload that is narrowed away entirely.
            (0x7f80_0001, 0x7e00),
            (0xff80_0001, 0xfe00),
            (0x7f80_1fff, 0x7e00),
        ] {
            let got = f32_to_half(f32::from_bits(bits));
            assert_eq!(got, h, "{bits:#010x}");
            assert!(half_to_f32(got).is_nan(), "{bits:#010x}");
        }
        assert_eq!(f32_to_half(f32::NAN) & 0x7e00, 0x7e00);
    }

    /// The midpoint of each pair of neighboring halves goes to the one with
    /// the even mantissa (it used to go up, always); a step to either side
    /// of the midpoint goes to that side. The pairs take in the step from
    /// zero, the one from subnormal to normal and each change of exponent,
    /// where the rounding carries.
    #[test]
    fn ties_go_to_the_even_half() {
        for lower in 0u16..0x7bff {
            let upper = lower + 1;
            // Exact: twelve significant bits.
            let mid = (half_to_f32(lower) + half_to_f32(upper)) * 0.5;
            let even = if lower & 1 == 0 { lower } else { upper };
            assert_eq!(f32_to_half(mid), even, "{lower:#06x}");
            assert_eq!(f32_to_half(-mid), even | 0x8000, "{lower:#06x}");
            assert_eq!(f32_to_half(toward(mid)), lower, "{lower:#06x}");
            assert_eq!(f32_to_half(-toward(mid)), lower | 0x8000, "{lower:#06x}");
            assert_eq!(f32_to_half(away(mid)), upper, "{lower:#06x}");
            assert_eq!(f32_to_half(-away(mid)), upper | 0x8000, "{lower:#06x}");
        }
        // One of each, by name: down to even, up to even, and a carry out
        // of the mantissa into the exponent.
        assert_eq!(f32_to_half(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_half(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
        assert_eq!(f32_to_half(2.0 - 2f32.powi(-12)), 0x4000);
        assert_eq!(f32_to_half(0.5 - 2f32.powi(-13)), 0x3800);
    }

    #[test]
    fn halves_overflow_to_infinity_from_halfway_past_the_largest() {
        // 65520 is halfway from the largest half (65504, an odd mantissa)
        // to 2^16: the tie goes to the even side, which is infinity.
        for (v, h) in [
            (toward(65520.0), 0x7bff),
            (65520.0, 0x7c00),
            (away(65520.0), 0x7c00),
            (65536.0, 0x7c00),
            (f32::MAX, 0x7c00),
        ] {
            assert_eq!(f32_to_half(v), h, "{v:e}");
            assert_eq!(f32_to_half(-v), h | 0x8000, "-{v:e}");
        }
    }

    #[test]
    fn halves_underflow_to_subnormals_then_a_signed_zero() {
        for (v, h) in [
            // 2^-25 is halfway from zero to the smallest subnormal: a tie,
            // which goes to zero's even mantissa.
            (away(2f32.powi(-25)), 0x0001),
            (2f32.powi(-25), 0x0000),
            (toward(2f32.powi(-25)), 0x0000),
            (2f32.powi(-26), 0x0000),
            // The smallest normal f32, and the smallest subnormal one.
            (f32::MIN_POSITIVE, 0x0000),
            (f32::from_bits(1), 0x0000),
            // Subnormal ties: 1.5 to 2, 2.5 to 2, and the largest
            // subnormal's to the smallest normal.
            (3.0 * 2f32.powi(-25), 0x0002),
            (5.0 * 2f32.powi(-25), 0x0002),
            (2047.0 * 2f32.powi(-25), 0x0400),
            (2f32.powi(-23), 0x0002),
        ] {
            assert_eq!(f32_to_half(v), h, "{v:e}");
            assert_eq!(f32_to_half(-v), h | 0x8000, "-{v:e}");
        }
    }

    /// A sweep of the f32 encodings, about a million of them across every
    /// exponent and both signs, against the search.
    #[test]
    fn halves_are_the_nearest_across_the_f32_range() {
        for bits in (0..=u32::MAX).step_by(4099) {
            let v = f32::from_bits(bits);
            let got = f32_to_half(v);
            if v.is_nan() {
                let quiet = ((bits >> 16) & 0x8000) as u16 | 0x7e00;
                assert_eq!(got & quiet, quiet, "{bits:#010x}");
            } else {
                assert_eq!(got, nearest_half(v), "{bits:#010x}");
            }
        }
    }
}
