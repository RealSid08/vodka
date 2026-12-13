//! Static samplers given to NVIDIA's Windows driver in one order in every run.
//!
//! The driver gives each distinct static sampler a place in a table of the
//! device's when a root signature with it is made, first come first served,
//! and a compiled pipeline holds its samplers' places. So does its cached
//! blob (`super::blobs`), and the driver takes the blob in a later run
//! whatever the places are then: the pipeline samples through other samplers,
//! with no error. The pipeline workers' order differs from run to run, so a
//! first start was right and the next ones showed blocky shadows and dark
//! skin (larpcity/larp #1858, #3431; gamingwithhomie/larp #1554, #1607).
//!
//! So the title's 27 static samplers ([`TITLE`]) are made right after the
//! device, in the table's order, and kept ([`prime`]). The places are part of
//! a blob's name ([`places`]): blobs written before this are not read.
//! Only VODKA's own blob names change: the serialized root signatures stay
//! byte for byte the same, so the driver's own shader cache still serves
//! what it holds, and pipelines without static samplers, AMD, Intel and Wine
//! are as before.
//!
//! The layer's own switches change some of the samplers for a run
//! ([`upgrade`]): `LARP_ANISO` raises the anisotropy of the plain
//! anisotropic ones, `LARP_ANISO_TRILINEAR=1` makes the wrap trilinear ones
//! anisotropic too, and `LARP_MIP_BIAS` lowers the LOD bias of the wrap
//! anisotropic and trilinear ones (`crate::mip_bias::current_offset`, frozen
//! for the run). The samplers made first are then the title's as upgraded
//! ([`table`], a sampler two upgrade alike made once), every root signature's
//! are upgraded alike (`super::host`), and every name with static samplers
//! carries the switches ([`Upgrade::tag`]), as does the warm manifest's
//! identity ([`identity`]): a run under other switches never reads a blob
//! made under these. All unset (the default): the title's own samplers.

use std::sync::{Mutex, OnceLock};

use larp_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};

/// Filter, the three address modes, LOD bias (bits), anisotropy, comparison,
/// border, least and greatest LOD (bits).
type Words = [u32; 10];

/// Every static sampler of the title's shaders and of `shaders/replace`
/// (25 from larpcity/larp #1858 + 2 pixel-shader samplers from #3431).
/// Append only: an entry's index is its place, which blobs are named by.
const TITLE: [Words; 27] = [
    [0x15, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x95, 0x4, 0x4, 0x3, 0x0, 0x1, 0x4, 0x2, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x3, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x95, 0x3, 0x3, 0x3, 0x0, 0x1, 0x4, 0x0, 0x0, 0x41400000],
    [0x14, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x1, 0x1, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x4, 0x4, 0x4, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x8, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0xbfc00000, 0x2, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
    [0x15, 0x1, 0x1, 0x1, 0xbf000000, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    // #3431: remaining two pixel-shader static samplers (linear mirror, point clamp/clamp/wrap)
    [0x15, 0x2, 0x2, 0x2, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
];

/// Part of the name of every blob with static samplers ([`places`]). Bumped
/// when a release must pass over earlier blobs with static samplers on native
/// Windows NVIDIA without touching serialized root signatures or the driver's
/// own shader cache.
/// 2: the switches' [`Upgrade::tag`] joined the names.
const GENERATION: u32 = 2;

const POINT: u32 = 0x0;
/// `D3D12_FILTER_MIN_MAG_MIP_LINEAR`.
const TRILINEAR: u32 = 0x15;
/// `D3D12_FILTER_ANISOTROPIC`.
const ANISOTROPIC: u32 = 0x55;
/// The reduction bits of a filter (comparison, minimum, maximum).
const REDUCTION: u32 = 0x180;
/// `D3D12_TEXTURE_ADDRESS_MODE_WRAP`.
const WRAP: u32 = 1;
/// `D3D12_COMPARISON_FUNC_NEVER`: no comparison.
const NEVER: u32 = 1;
/// `D3D12_REQ_MAXANISOTROPY`.
const MAX_ANISOTROPY: u32 = 16;
/// The lowest bias the switches give a static sampler.
const LOWEST_BIAS: f32 = -3.0;

/// What the switches ask of the static samplers in a run, normalised so that
/// two asks that change nothing differently are equal ([`Upgrade::new`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Upgrade {
    /// `LARP_ANISO`: the anisotropy floor, 1 to 16.
    aniso: Option<u32>,
    /// `LARP_ANISO_TRILINEAR`: only with a floor above 1.
    trilinear: bool,
    /// `LARP_MIP_BIAS`: only a finite negative offset, at least
    /// [`LOWEST_BIAS`].
    bias: Option<f32>,
}

impl Upgrade {
    const NONE: Self = Self { aniso: None, trilinear: false, bias: None };

    fn new(aniso: Option<u32>, trilinear: bool, bias: Option<f32>) -> Self {
        let aniso = aniso.map(|n| n.clamp(1, MAX_ANISOTROPY));
        let trilinear = trilinear && aniso.is_some_and(|n| n > 1);
        let bias = bias.filter(|b| b.is_finite() && *b < 0.0).map(|b| b.max(LOWEST_BIAS));
        Self { aniso, trilinear, bias }
    }

    /// The part of every name with static samplers that says the switches:
    /// fixed length, zeros where unset.
    fn tag(&self) -> [u8; 9] {
        let mut tag = [0u8; 9];
        tag[..4].copy_from_slice(&self.aniso.unwrap_or(0).to_le_bytes());
        tag[4] = u8::from(self.trilinear);
        tag[5..].copy_from_slice(&self.bias.map_or(0, f32::to_bits).to_le_bytes());
        tag
    }
}

/// What the switches asked for at the start, read once.
fn asked() -> Upgrade {
    static ASKED: OnceLock<Upgrade> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let asked = Upgrade::new(
            crate::sampler::aniso_override(),
            crate::sampler::aniso_trilinear(),
            crate::mip_bias::current_offset(),
        );
        if asked != Upgrade::NONE {
            tracing::info!(?asked, "static samplers: upgraded by the switches for this run");
        }
        asked
    })
}

/// A static sampler's words with the switches' upgrade: never a point,
/// comparison or minimum/maximum sampler. With `aniso`, a plain anisotropic
/// sampler takes the larger of its anisotropy and `aniso` (within 16); with
/// `promote_trilinear` too (and `aniso` above 1), so does a wrap/wrap/wrap
/// trilinear one, which becomes anisotropic. With a negative `bias_offset`
/// (held to -3), a wrap (U and V) anisotropic or trilinear sampler with a
/// LOD range takes it as a floor: the lower of its own bias and the offset,
/// so a title bias already lower (index 18's -1.5) is not added to. All
/// `None`/`false`: `w` as it came.
pub(crate) fn upgrade_words(mut w: Words, aniso: Option<u32>, promote_trilinear: bool, bias_offset: Option<f32>) -> Words {
    let Upgrade { aniso, trilinear, bias } = Upgrade::new(aniso, promote_trilinear, bias_offset);
    let [filter, u, v, address_w, _, _, comparison, _, min_lod, max_lod] = w;
    if filter == POINT || filter & REDUCTION != 0 || comparison != NEVER {
        return w;
    }
    if let Some(cap) = aniso {
        if filter == ANISOTROPIC {
            w[5] = w[5].max(cap).min(MAX_ANISOTROPY);
        } else if trilinear && filter == TRILINEAR && [u, v, address_w] == [WRAP; 3] {
            w[0] = ANISOTROPIC;
            w[5] = w[5].max(cap).min(MAX_ANISOTROPY);
        }
    }
    if let Some(delta) = bias
        && (filter == ANISOTROPIC || filter == TRILINEAR)
        && u == WRAP
        && v == WRAP
        && f32::from_bits(min_lod) < f32::from_bits(max_lod)
        && delta < f32::from_bits(w[4])
    {
        w[4] = delta.to_bits();
    }
    w
}

/// `s` with this run's switches ([`upgrade_words`]); with none, as it came.
/// For every static sampler of a root signature, before [`places`].
pub(crate) fn upgrade(s: StaticSampler) -> StaticSampler {
    let asked = asked();
    if asked == Upgrade::NONE {
        return s;
    }
    sampler_of(&upgrade_words(words(&s), asked.aniso, asked.trilinear, asked.bias))
}

/// [`TITLE`] as this run's switches upgrade it, each distinct sampler once
/// (the driver gives two alike one place): the order [`prime`] makes them in.
fn table() -> &'static [Words] {
    static TABLE: OnceLock<Vec<Words>> = OnceLock::new();
    TABLE.get_or_init(|| table_for(asked()))
}

fn table_for(asked: Upgrade) -> Vec<Words> {
    let mut table = Vec::with_capacity(TITLE.len());
    for w in TITLE {
        let w = upgrade_words(w, asked.aniso, asked.trilinear, asked.bias);
        if !table.contains(&w) {
            table.push(w);
        }
    }
    table
}

/// The samplers made, by place, and their root signatures: kept, so that the
/// driver keeps the places.
struct Made {
    samplers: Vec<Words>,
    _roots: Vec<ID3D12RootSignature>,
}

// SAFETY: D3D12 objects are free-threaded; these are only held.
unsafe impl Send for Made {}

/// Set by [`prime`] where the order matters (NVIDIA, native Windows).
static MADE: OnceLock<Mutex<Made>> = OnceLock::new();

/// Makes the title's samplers in their order. Called right after the device
/// is made, before anything else has a static sampler.
pub(crate) fn prime(device: &ID3D12Device) {
    // The switches are read here, on every host, so the bias the run's
    // static samplers take is frozen at the same moment everywhere.
    let table = table();
    if crate::host::on_wine() || !nvidia(device) {
        return;
    }
    let mut roots = Vec::with_capacity(table.len());
    for w in table {
        match root_with(device, w) {
            Ok(root) => roots.push(root),
            Err(e) => {
                tracing::warn!(error = %e, sampler = ?w, "static samplers: one was refused, pipelines with any are not kept");
                let _ = MADE.set(Mutex::new(Made { samplers: Vec::new(), _roots: roots }));
                return;
            }
        }
    }
    tracing::info!(samplers = roots.len(), "static samplers: made first, in a fixed order (NVIDIA)");
    let _ = MADE.set(Mutex::new(Made { samplers: table.to_vec(), _roots: roots }));
}

/// What the name of a blob takes besides its root signature: the places of
/// its samplers. Empty without samplers and where the order does not matter.
/// For a sampler not in [`TITLE`] the place is this run's own, and so is the
/// name: a later run never reads the blob. Call before the root signature is
/// made, with the samplers [`upgrade`] gave.
pub(crate) fn places(device: &ID3D12Device, samplers: &[StaticSampler]) -> Vec<u8> {
    let Some(made) = MADE.get().filter(|_| !samplers.is_empty()) else {
        return Vec::new();
    };
    let mut made = made.lock().unwrap_or_else(|e| e.into_inner());
    let Made { samplers: list, _roots: roots } = &mut *made;
    places_in(
        table(),
        list,
        samplers,
        &asked().tag(),
        || {
            RUN_OWN.set(true);
            run()
        },
        |w| match root_with(device, w) {
            Ok(root) => roots.push(root),
            Err(e) => tracing::warn!(error = %e, "static samplers: refused"),
        },
    )
}

thread_local! {
    /// A name [`places`] made on this thread since [`take_run_own`] holds
    /// this run's own number.
    static RUN_OWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a name [`places`] made on this thread since the last call holds
/// this run's own number: its blob is never read in a later run, which must
/// not pass the pipeline over for it (`super::manifest`).
pub(crate) fn take_run_own() -> bool {
    RUN_OWN.replace(false)
}

/// What [`places`] puts in this run's names, for the identity of the
/// pipelines' warm manifest (`super::manifest`): nothing where the order does
/// not matter, the places of [`table`] when [`prime`] made it whole, or this
/// run's own places when it refused one; each with [`GENERATION`] and the
/// switches' [`Upgrade::tag`], which change root signatures and names on
/// every host.
pub(crate) fn identity() -> &'static [u8] {
    static IDENTITIES: OnceLock<[Vec<u8>; 3]> = OnceLock::new();
    let [unordered, title, own] = IDENTITIES.get_or_init(|| {
        let tail = [GENERATION.to_le_bytes().as_slice(), asked().tag().as_slice()].concat();
        let bases: [&[u8]; 3] = [b"unordered", b"title places", b"this run's places"];
        bases.map(|base| [base, tail.as_slice()].concat())
    });
    let Some(made) = MADE.get() else {
        return unordered;
    };
    let made = made.lock().unwrap_or_else(|e| e.into_inner());
    if made.samplers.starts_with(table()) { title } else { own }
}

/// The places of `samplers` in `made`, which starts as `title` (this run's
/// [`table`]), appending any not in it; named with `tag` ([`Upgrade::tag`]).
fn places_in(
    title: &[Words],
    made: &mut Vec<Words>,
    samplers: &[StaticSampler],
    tag: &[u8],
    run: impl Fn() -> u128,
    mut unlisted: impl FnMut(&Words),
) -> Vec<u8> {
    let mut places = Vec::with_capacity(samplers.len());
    for s in samplers {
        let w = words(s);
        let place = made.iter().position(|m| *m == w).unwrap_or_else(|| {
            tracing::warn!(sampler = ?w, "static samplers: one not in the list, its pipelines are compiled at every start");
            unlisted(&w);
            made.push(w);
            made.len() - 1
        });
        places.push((place as u32, (title.get(place) != Some(&w)).then(&run)));
    }
    encode(&places, tag)
}

fn encode(places: &[(u32, Option<u128>)], tag: &[u8]) -> Vec<u8> {
    if places.is_empty() {
        return Vec::new();
    }
    let mut name = b"sampler places".to_vec();
    name.extend(GENERATION.to_le_bytes());
    name.extend(tag);
    for &(place, run) in places {
        name.extend(place.to_le_bytes());
        if let Some(run) = run {
            name.extend(run.to_le_bytes());
        }
    }
    name
}

fn run() -> u128 {
    static RUN: OnceLock<u128> = OnceLock::new();
    *RUN.get_or_init(|| std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos()) ^ u128::from(std::process::id()) << 96)
}

fn nvidia(device: &ID3D12Device) -> bool {
    // SAFETY: plain calls on live objects.
    unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .is_ok_and(|d| d.VendorId == 0x10de)
    }
}

fn words(s: &StaticSampler) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter,
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

/// [`words`] back as a sampler.
fn sampler_of(w: &Words) -> StaticSampler {
    StaticSampler {
        filter: w[0],
        address: [w[1], w[2], w[3]],
        mip_lod_bias: f32::from_bits(w[4]),
        max_anisotropy: w[5],
        comparison: w[6],
        border: w[7],
        min_lod: f32::from_bits(w[8]),
        max_lod: f32::from_bits(w[9]),
    }
}

fn root_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(w[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
        MipLODBias: f32::from_bits(w[4]),
        MaxAnisotropy: w[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
        MinLOD: f32::from_bits(w[8]),
        MaxLOD: f32::from_bits(w[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumStaticSamplers: 1, pStaticSamplers: &sampler, ..Default::default() };
    // SAFETY: the description points at `sampler`, which lives through the
    // call; the blob is read before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(w: &Words) -> StaticSampler {
        sampler_of(w)
    }

    #[test]
    fn the_titles_samplers_are_distinct() {
        let distinct: std::collections::HashSet<_> = TITLE.iter().collect();
        assert_eq!(distinct.len(), TITLE.len());
    }

    #[test]
    fn places_lookup_encodes_title_and_unlisted_with_generation() {
        use std::cell::Cell;
        let root = b"a serialized root signature".as_slice();
        let named = |places: &[u8]| super::super::blobs::name("compute", &[root, places].concat(), &[b"code"], "");
        let none = Upgrade::NONE.tag();
        let tag = |places: &[u32]| {
            let mut bytes = b"sampler places".to_vec();
            bytes.extend(GENERATION.to_le_bytes());
            bytes.extend(none);
            places.iter().for_each(|p| bytes.extend(p.to_le_bytes()));
            bytes
        };
        let run_id = 0x0123_4567_89ab_cdef_0011_2233_4455_6677u128;
        let runs = Cell::new(0);
        let run = || {
            runs.set(runs.get() + 1);
            run_id
        };
        let made_now = Cell::new(0);
        let mut made = TITLE.to_vec();

        for (i, w) in TITLE.iter().enumerate() {
            let now = places_in(&TITLE, &mut made, &[sampler(w)], &none, run, |_| made_now.set(made_now.get() + 1));
            assert_eq!(now, tag(&[i as u32]));
        }
        let two = places_in(&TITLE, &mut made, &[sampler(&TITLE[3]), sampler(&TITLE[5])], &none, run, |_| unreachable!());
        assert_eq!(two, tag(&[3, 5]));
        assert_eq!((runs.get(), made_now.get(), made.len()), (0, 0, TITLE.len()));

        let mut other = TITLE[0];
        other[4] = 0.25f32.to_bits();
        let first = places_in(&TITLE, &mut made, &[sampler(&TITLE[2]), sampler(&other)], &none, run, |w| {
            assert_eq!(*w, other);
            made_now.set(made_now.get() + 1);
        });
        let mut own = tag(&[2, TITLE.len() as u32]);
        own.extend(run_id.to_le_bytes());
        assert_eq!(first, own);
        assert_eq!((runs.get(), made_now.get(), made.len(), made[TITLE.len()]), (1, 1, TITLE.len() + 1, other));
        assert!(places_in(&TITLE, &mut made, &[], &none, run, |_| unreachable!()).is_empty());
        assert_eq!(named(&[]), super::super::blobs::name("compute", root, &[b"code"], ""));
    }

    const ALL: Upgrade = Upgrade { aniso: Some(16), trilinear: true, bias: Some(-1.0) };

    fn up(w: Words, a: Upgrade) -> Words {
        upgrade_words(w, a.aniso, a.trilinear, a.bias)
    }

    /// The words of `w` but the ones at `changed`.
    fn same_but(a: &Words, b: &Words, changed: &[usize]) -> bool {
        (0..10).all(|i| changed.contains(&i) || a[i] == b[i])
    }

    #[test]
    fn nothing_asked_changes_nothing() {
        for w in TITLE {
            assert_eq!(up(w, Upgrade::NONE), w);
            assert_eq!(words(&sampler_of(&w)), w);
        }
        assert_eq!(table_for(Upgrade::NONE), TITLE);
        // Asks that change nothing are the same ask, with the same tag.
        assert_eq!(Upgrade::new(None, true, None), Upgrade::NONE);
        assert_eq!(Upgrade::new(None, false, Some(0.5)), Upgrade::NONE);
        assert_eq!(Upgrade::new(None, false, Some(f32::NAN)), Upgrade::NONE);
        assert_eq!(Upgrade::new(Some(1), true, None), Upgrade::new(Some(1), false, None));
    }

    #[test]
    fn plain_anisotropic_samplers_take_16x() {
        // 4x (10, 14, 16), 8x (17) and 2x (18, the -1.5 wrap material one).
        for (i, own) in [(10, 4), (14, 4), (16, 4), (17, 8), (18, 2)] {
            let w = TITLE[i];
            assert_eq!((w[0], w[5]), (ANISOTROPIC, own), "{i}");
            let up16 = upgrade_words(w, Some(16), false, None);
            assert_eq!(up16[5], 16, "{i}");
            assert!(same_but(&up16, &w, &[5]), "{i}");
            // Never lowered; held to 16.
            assert_eq!(upgrade_words(w, Some(1), false, None)[5], own, "{i}");
            assert_eq!(upgrade_words(w, Some(99), false, None)[5], 16, "{i}");
        }
    }

    #[test]
    fn comparison_point_and_reduction_samplers_are_kept() {
        for i in [4, 8, 2, 7, 11, 23, 26] {
            assert!(TITLE[i][0] == POINT || TITLE[i][0] == 0x95, "{i}");
            assert_eq!(up(TITLE[i], ALL), TITLE[i], "{i}");
            assert_eq!(up(TITLE[i], Upgrade { bias: Some(-3.0), ..ALL }), TITLE[i], "{i}");
        }
        let mut compared = TITLE[10];
        compared[6] = 4;
        assert_eq!(up(compared, ALL), compared);
        for reduction in [0x80, 0x100, 0x180] {
            let mut reduced = TITLE[10];
            reduced[0] |= reduction;
            assert_eq!(up(reduced, ALL), reduced, "{reduction:#x}");
            let mut reduced = TITLE[1];
            reduced[0] |= reduction;
            assert_eq!(up(reduced, ALL), reduced, "{reduction:#x}");
        }
        // Bilinear (mip point) samplers are not trilinear ones.
        for i in [3, 9, 13, 15] {
            assert_eq!(up(TITLE[i], ALL), TITLE[i], "{i}");
        }
    }

    #[test]
    fn wrap_trilinear_samplers_become_anisotropic_only_when_asked() {
        for i in [1, 20] {
            let w = TITLE[i];
            assert_eq!((w[0], &w[1..4], w[5]), (TRILINEAR, &[WRAP; 3][..], 1), "{i}");
            assert_eq!(upgrade_words(w, Some(16), false, None), w, "{i}");
            let promoted = upgrade_words(w, Some(16), true, None);
            assert_eq!((promoted[0], promoted[5]), (ANISOTROPIC, 16), "{i}");
            assert!(same_but(&promoted, &w, &[0, 5]), "{i}");
            // Not without a floor, nor at 1x.
            assert_eq!(upgrade_words(w, None, true, None), w, "{i}");
            assert_eq!(upgrade_words(w, Some(1), true, None), w, "{i}");
        }
    }

    #[test]
    fn clamp_border_and_mirror_trilinear_samplers_are_never_promoted() {
        for (i, w) in TITLE.iter().enumerate() {
            if w[0] != TRILINEAR || w[1..4] == [WRAP; 3] {
                continue;
            }
            let promoted = upgrade_words(*w, Some(16), true, None);
            assert_eq!(promoted, *w, "{i}");
        }
        // Clamp (0), border (5, 6, 19), partial wrap (12, 21, 22, 24), mirror (25).
        for i in [0, 5, 6, 12, 19, 21, 22, 24, 25] {
            assert_eq!(upgrade_words(TITLE[i], Some(16), true, None), TITLE[i], "{i}");
        }
    }

    #[test]
    fn the_bias_is_a_floor_and_never_doubles_a_titles_own() {
        let bias = |w: &Words| f32::from_bits(w[4]);
        assert_eq!(bias(&TITLE[18]), -1.5);
        // Index 18 already carries -1.5: kept, not -2.5 or -3.0.
        let w18 = upgrade_words(TITLE[18], None, false, Some(-1.0));
        assert_eq!((bias(&w18), w18), (-1.5, TITLE[18]));
        assert_eq!(bias(&up(TITLE[18], ALL)), -1.5);
        // A lower ask is the floor, held to -3.
        assert_eq!(bias(&upgrade_words(TITLE[18], None, false, Some(-2.0))), -2.0);
        assert_eq!(bias(&upgrade_words(TITLE[18], None, false, Some(-9.0))), -3.0);
        // Wrap anisotropic (10) and trilinear (1, 20 at -0.5) take the floor.
        for i in [10, 1, 20] {
            let w = upgrade_words(TITLE[i], None, false, Some(-1.0));
            assert_eq!(bias(&w), -1.0, "{i}");
            assert!(same_but(&w, &TITLE[i], &[4]), "{i}");
        }
        // Not wrap in U and V, or a positive or zero offset: kept.
        for i in [0, 12, 14, 16, 17, 19, 25] {
            assert_eq!(upgrade_words(TITLE[i], None, false, Some(-1.0)), TITLE[i], "{i}");
        }
        for i in [1, 10, 18, 20] {
            assert_eq!(upgrade_words(TITLE[i], None, false, Some(0.5)), TITLE[i], "{i}");
            assert_eq!(upgrade_words(TITLE[i], None, false, Some(0.0)), TITLE[i], "{i}");
        }
        // A flat LOD range is kept.
        let mut flat = TITLE[10];
        flat[9] = flat[8];
        assert_eq!(upgrade_words(flat, None, false, Some(-1.0)), flat);
    }

    #[test]
    fn places_follow_the_upgraded_table_prime_makes() {
        for asked in [
            Upgrade::NONE,
            Upgrade::new(Some(16), false, None),
            Upgrade::new(Some(16), true, None),
            Upgrade::new(Some(8), true, Some(-1.585)),
            Upgrade::new(None, false, Some(-1.0)),
        ] {
            let table = table_for(asked);
            let distinct: std::collections::HashSet<_> = table.iter().collect();
            assert_eq!(distinct.len(), table.len(), "{asked:?}");
            let tag = asked.tag();
            let mut made = table.clone();
            for (i, w) in TITLE.iter().enumerate() {
                let upgraded = up(*w, asked);
                let place = table.iter().position(|t| *t == upgraded).expect("in the table") as u32;
                let named = places_in(&table, &mut made, &[sampler(&upgraded)], &tag, || unreachable!(), |_| unreachable!());
                let mut want = b"sampler places".to_vec();
                want.extend(GENERATION.to_le_bytes());
                want.extend(tag);
                want.extend(place.to_le_bytes());
                assert_eq!(named, want, "{asked:?} {i}");
            }
            assert_eq!(made, table, "{asked:?}");
        }
        // 16x makes 16 and 17 (4x and 8x clamp) one sampler, and promotion
        // makes 1 one with 10: they share a place, and later ones move up.
        let table = table_for(Upgrade::new(Some(16), true, None));
        assert_eq!(table.len(), TITLE.len() - 2);
        let at = |i: usize| table.iter().position(|t| *t == up(TITLE[i], Upgrade::new(Some(16), true, None)));
        assert_eq!(at(16), at(17));
        assert_eq!(at(1), at(10));
        assert_eq!(at(1), Some(1));
    }

    #[test]
    fn the_switches_change_the_names() {
        let tags = [
            Upgrade::NONE,
            Upgrade::new(Some(16), false, None),
            Upgrade::new(Some(8), false, None),
            Upgrade::new(Some(16), true, None),
            Upgrade::new(None, false, Some(-1.0)),
            Upgrade::new(Some(16), true, Some(-1.0)),
        ]
        .map(|a| a.tag());
        let distinct: std::collections::HashSet<_> = tags.iter().collect();
        assert_eq!(distinct.len(), tags.len());
        assert_eq!(Upgrade::NONE.tag(), [0; 9]);
        let one: [(u32, Option<u128>); 1] = [(0, None)];
        assert_ne!(encode(&one, &tags[0]), encode(&one, &tags[1]));
        assert!(encode(&[], &tags[1]).is_empty());
    }
}
