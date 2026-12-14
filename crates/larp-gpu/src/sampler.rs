//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)
//!
//! The description is the title's own: its LOD bias is as the title gave
//! it. The one place a bias of the layer's is added is `LARP_MIP_BIAS`
//! ([`crate::mip_bias`]), over the finished description of either form, so
//! no two biases stack.
//!
//! `LARP_ANISO=<1..=16>` ([`anisotropic`]): an opt-in floor for the
//! anisotropy of the samplers the title makes (`CreateSampler` and
//! `CreateSamplerX`) that already filter anisotropically
//! (`D3D12_FILTER_ANISOTROPIC`, 0x55): theirs becomes the larger of the
//! title's and the one asked (`LARP_ANISO=16`: 16x). Unset, empty or
//! unreadable: every description as the title made it. Kept as they are
//! either way: samplers that do not filter anisotropically (the layer does
//! not turn a bilinear or trilinear sampler into an anisotropic one), and
//! anisotropic comparison and minimum/maximum samplers.
//!
//! The static samplers in root signatures take the same floor
//! (`crate::pipeline::samplers::upgrade`, which reads [`aniso_override`]).
//! `LARP_ANISO_TRILINEAR=1` ([`aniso_trilinear`], off by default, only with
//! `LARP_ANISO` above 1): their plain wrap/wrap/wrap trilinear samplers
//! (0x15) become anisotropic at the floor too. Dynamic samplers are never
//! promoted.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

/// The environment variable of the anisotropy floor.
pub(crate) const ANISO_SWITCH: &str = "LARP_ANISO";

/// The most anisotropy D3D12 takes (`D3D12_REQ_MAXANISOTROPY`).
const MAX_ANISOTROPY: u32 = 16;

/// The anisotropy a value of [`ANISO_SWITCH`] asks for: a whole number, held
/// to D3D12's 1 to 16; anything else is none.
pub(crate) fn parse_anisotropy(value: &str) -> Option<u32> {
    value.trim().parse::<u32>().ok().map(|n| n.clamp(1, MAX_ANISOTROPY))
}

/// What [`ANISO_SWITCH`] asked for at the start, said once.
fn asked_anisotropy() -> Option<u32> {
    static ASKED: OnceLock<Option<u32>> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let value = std::env::var(ANISO_SWITCH).ok()?;
        let asked = parse_anisotropy(&value);
        match asked {
            Some(n) => tracing::info!(
                "{ANISO_SWITCH}: the title's anisotropic samplers, static ones in root signatures included, \
                 filter at {n}x or more (the others are as the title made them)"
            ),
            None if !value.trim().is_empty() => {
                tracing::warn!("{ANISO_SWITCH}={value} is not a whole number from 1 to 16, not used")
            }
            None => {}
        }
        asked
    })
}

/// What [`ANISO_SWITCH`] asked for at the start (`None`: unset, empty or
/// unreadable), for the static samplers (`crate::pipeline::samplers`).
pub(crate) fn aniso_override() -> Option<u32> {
    asked_anisotropy()
}

/// The environment variable that lets the static samplers' wrap trilinear
/// samplers become anisotropic ([`aniso_trilinear`]).
pub(crate) const ANISO_TRILINEAR_SWITCH: &str = "LARP_ANISO_TRILINEAR";

/// Whether a value of [`ANISO_TRILINEAR_SWITCH`] turns it on: `1`, `on`,
/// `true` or `yes` (any case); anything else, unset included, is off.
pub(crate) fn parse_trilinear(value: &str) -> bool {
    ["1", "on", "true", "yes"].iter().any(|w| w.eq_ignore_ascii_case(value.trim()))
}

/// Whether [`ANISO_TRILINEAR_SWITCH`] was on at the start: the static
/// samplers' plain wrap trilinear samplers (0x15) then filter
/// anisotropically at [`aniso_override`]'s floor. Off by default; nothing
/// without [`ANISO_SWITCH`].
pub(crate) fn aniso_trilinear() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var(ANISO_TRILINEAR_SWITCH).is_ok_and(|v| parse_trilinear(&v));
        if on {
            tracing::info!(
                "{ANISO_TRILINEAR_SWITCH}: the static samplers' wrap trilinear samplers filter anisotropically \
                 at {ANISO_SWITCH}'s floor (none without it)"
            );
        }
        on
    })
}

/// `desc` with its anisotropy raised to `asked` where it is a plain
/// anisotropic sampler (never lowered: the larger of the two, within D3D12's
/// most); every other sampler, and every sampler with nothing asked, as it
/// came.
pub(crate) fn raise_anisotropy(mut desc: D3D12_SAMPLER_DESC, asked: Option<u32>) -> D3D12_SAMPLER_DESC {
    if let Some(asked) = asked
        && desc.Filter == D3D12_FILTER_ANISOTROPIC
    {
        desc.MaxAnisotropy = desc.MaxAnisotropy.max(asked.clamp(1, MAX_ANISOTROPY)).min(MAX_ANISOTROPY);
    }
    desc
}

/// A finished description of a sampler the title makes, with
/// [`ANISO_SWITCH`]'s floor on its anisotropy. Unset (the default): `desc` as
/// it came, at the cost of one `OnceLock` read.
pub(crate) fn anisotropic(desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    raise_anisotropy(desc, asked_anisotropy())
}

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            // The title's own (`LARP_MIP_BIAS` adds to it later, once:
            // `crate::mip_bias`; Tequila 94e3ef8: leave LARP_MIP_BIAS to the
            // shared host policy).
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, MAX_ANISOTROPY)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINEAR: Fields = Fields {
        mag: 1,
        min: 1,
        mip: 2,
        mode: 0,
        address: [1; 3],
        anisotropy: 8,
        compare: 1,
        min_lod: 0.0,
        max_lod: 8.0,
        bias: 0.5,
        border: [0.0; 4],
    };

    /// The decoder adds no bias of the layer's: `LARP_MIP_BIAS` is added
    /// once, by `crate::mip_bias`, over what comes from here.
    #[test]
    fn the_description_keeps_the_titles_bias() {
        for fields in [
            LINEAR,
            Fields { min: 3, ..LINEAR },
            Fields { mag: 3, min: 3, ..LINEAR },
            Fields { compare: 2, ..LINEAR },
            Fields { mode: 1, ..LINEAR },
            Fields { mip: 0, ..LINEAR },
            Fields { mag: 0, min: 0, ..LINEAR },
            Fields { bias: -2.25, ..LINEAR },
        ] {
            assert_eq!(fields.host().MipLODBias, fields.bias, "{fields:?}");
        }
        let mut words = [0u32; 27];
        (words[1], words[2], words[3]) = (1, 1, 2);
        words[10] = 8.0f32.to_bits();
        words[11] = (-0.75f32).to_bits();
        assert_eq!(console(&words).MipLODBias, -0.75);
    }

    #[test]
    fn the_anisotropy_switch_parses_and_clamps() {
        assert_eq!(parse_anisotropy("16"), Some(16));
        assert_eq!(parse_anisotropy(" 8 "), Some(8));
        assert_eq!(parse_anisotropy("1"), Some(1));
        // Held to D3D12's range.
        assert_eq!(parse_anisotropy("0"), Some(1));
        assert_eq!(parse_anisotropy("17"), Some(16));
        assert_eq!(parse_anisotropy("64"), Some(16));
        assert_eq!(parse_anisotropy("4294967295"), Some(16));
        // Not a whole number: nothing asked.
        for unreadable in ["", " ", "-4", "4.5", "16x", "max", "on", "4294967296"] {
            assert_eq!(parse_anisotropy(unreadable), None, "{unreadable:?}");
        }
    }

    #[test]
    fn the_trilinear_switch_parses() {
        for on in ["1", " on ", "TRUE", "yes"] {
            assert!(parse_trilinear(on), "{on:?}");
        }
        for off in ["", "0", "off", "no", "2", "maybe"] {
            assert!(!parse_trilinear(off), "{off:?}");
        }
    }

    #[test]
    fn the_anisotropy_asked_raises_plain_anisotropic_samplers_only() {
        let aniso = |anisotropy: u32| Fields { mag: 3, min: 3, anisotropy, ..LINEAR }.host();
        assert_eq!(aniso(4).Filter, D3D12_FILTER_ANISOTROPIC);
        let raised = |desc: D3D12_SAMPLER_DESC, asked: Option<u32>| raise_anisotropy(desc, asked).MaxAnisotropy;
        // The larger of the title's and the one asked, never past 16.
        assert_eq!(raised(aniso(4), Some(16)), 16);
        assert_eq!(raised(aniso(4), Some(8)), 8);
        assert_eq!(raised(aniso(16), Some(4)), 16);
        assert_eq!(raised(aniso(8), Some(8)), 8);
        assert_eq!(raised(aniso(1), Some(1)), 1);
        assert_eq!(raised(aniso(4), Some(99)), 16);
        assert_eq!(raised(aniso(4), Some(0)), 4);
        let mut invalid = aniso(4);
        invalid.MaxAnisotropy = 40;
        assert_eq!(raised(invalid, Some(2)), 16);
        // Nothing asked (the default): every description as it came.
        for desc in [aniso(4), LINEAR.host(), invalid] {
            assert_eq!(format!("{:?}", raise_anisotropy(desc, None)), format!("{desc:?}"));
        }
        // Only the anisotropy changes.
        let mut back = raise_anisotropy(aniso(4), Some(16));
        back.MaxAnisotropy = 4;
        assert_eq!(format!("{back:?}"), format!("{:?}", aniso(4)));
        // Not anisotropic, or anisotropic with a comparison or a minimum or
        // maximum reduction: as the title made them.
        for kept in [
            LINEAR,
            Fields { mag: 0, min: 0, mip: 0, ..LINEAR },
            Fields { mag: 3, min: 3, compare: 4, ..LINEAR },
            Fields { mag: 3, min: 3, mode: 1, ..LINEAR },
            Fields { mag: 3, min: 3, mode: 2, ..LINEAR },
        ] {
            let desc = kept.host();
            assert_ne!(desc.Filter, D3D12_FILTER_ANISOTROPIC, "{kept:?}");
            assert_eq!(format!("{:?}", raise_anisotropy(desc, Some(16))), format!("{desc:?}"), "{kept:?}");
        }
    }

    #[test]
    fn console_passes_title_bias_to_the_shared_policy_unchanged() {
        let mut words = [0; 27];
        words[10] = 8.0f32.to_bits();
        for filters in [[1, 1, 2], [3, 3, 2], [0, 0, 1], [1, 1, 0]] {
            words[1..=3].copy_from_slice(&filters);
            for bias in [-1.5f32, -0.0, 0.5] {
                words[11] = bias.to_bits();
                assert_eq!(console(&words).MipLODBias.to_bits(), words[11]);
            }
        }
    }
}
