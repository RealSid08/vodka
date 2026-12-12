//! A console wave64 compute program on a host of 32-lane waves runs each console wave as two
//! host waves that exchange through group memory (`lower.rs`, `Lower::exchange_halves`). With
//! the two pairs of dwords taken in turn ([`super::lower::exchange_pingpong`]) an exchange
//! needs one group barrier instead of two; the DXIL stays valid, in straight code and in a
//! loop (the turn joined at the loop's header), and the group memory stays within D3D12's
//! 32 KiB.

use super::{HostShader, ShaderError};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
/// Inline constants 0 and 1.
const ZERO: u32 = 128;
const ONE: u32 = 129;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
}

/// SOP1 `s_bcnt1_i32_b64 sdst, vcc`: the console wave's lanes in VCC, a mask read as a number.
const fn s_bcnt1_vcc(sdst: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x10 << 8 | VCC_LO
}

/// SOP2 `s_add_u32 sdst, src0, src1`.
const fn s_add_u32(sdst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | sdst << 16 | src1 << 8 | src0
}

/// VOPC `v_cmp_eq_u32 vcc, s<sgpr>, v0`.
const fn v_cmp_eq_s_v0(sgpr: u32) -> u32 {
    0x7C00_0000 | 0xC2 << 17 | sgpr
}

/// SOPC `s_cmp_lt_u32 src0, src1`.
const fn s_cmp_lt_u32(src0: u32, src1: u32) -> u32 {
    0xBF00_0000 | 0x0A << 16 | src1 << 8 | src0
}

/// SOPP `s_cbranch_scc1` by `dwords` from the next instruction.
const fn s_cbranch_scc1(dwords: i16) -> u32 {
    0xBF80_0000 | 0x05 << 16 | dwords as u16 as u32
}

/// VOP1 `v_mov_b32 v0, s<sgpr>`.
const fn v_mov_v0_s(sgpr: u32) -> u32 {
    0x7E00_0000 | 0x001 << 9 | sgpr
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
const fn s_load_dwordx4(dst: u32, base: u32) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | dst << 6 | (base >> 1), 125 << 25]
}

/// Four exchanges in straight code: each of the lane masks `v0 == s0..s3` read as a number
/// (each host wave counts its half, the halves exchange their ballots), summed into `v0`.
fn four_masks() -> Vec<u32> {
    let mut body = Vec::new();
    for k in 0..4 {
        body.extend([v_cmp_eq_s_v0(k), s_bcnt1_vcc(12 + k)]);
    }
    body.extend([s_add_u32(12, 12, 13), s_add_u32(12, 12, 14), s_add_u32(12, 12, 15), v_mov_v0_s(12)]);
    body
}

/// One exchange in a loop the wave goes round together (a scalar count up to `s0`): the lanes
/// where `v0 == i`, counted and summed into `v0`.
fn mask_loop() -> Vec<u32> {
    vec![
        s_mov_b32(12, ZERO),
        s_mov_b32(16, ZERO),
        // loop:
        v_cmp_eq_s_v0(16),
        s_bcnt1_vcc(17),
        s_add_u32(12, 12, 17),
        s_add_u32(16, 16, ONE),
        s_cmp_lt_u32(16, 0),
        s_cbranch_scc1(-6),
        v_mov_v0_s(12),
    ]
}

/// A console wave64 compute program in a group of `threads` with `lds_bytes` of group memory
/// and a raw buffer view in its table (`s4`, `s0..s3` root constants): `s[8:11]` holds the
/// view, then `body` runs and every lane stores `v0` at byte 0. Translated as [`super::emit`]
/// does for a host of 32-lane waves, with the exchanges' pairs taken in turn (`pingpong`) or
/// not; validated where the validator loads (`validate`). Also the group barriers and the
/// exchanges through the pairs taken in turn of the lowering ([`super::lower::test_syncs`]).
fn emitted(
    body: &[u32],
    threads: u32,
    lds_bytes: u32,
    pingpong: bool,
    validate: bool,
) -> (Result<HostShader, ShaderError>, (u32, u32)) {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(body);
    // buffer_store_dword v0, off, s[8:11], 0
    words.extend([0x38 << 26 | 0x1C << 18, 0x80 << 24 | (8 >> 2) << 16]);
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        // (LDS in 512-byte units at bits 15..23)
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | (lds_bytes / 512) << 15, threads: [threads, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
    let before = super::lower::TEST_HOST_WAVE32.replace(Some(true));
    let shader = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::lower::with_exchange_pingpong(pingpong, || super::emit(&c, &native, &p, &st, &io, &res))
    }));
    super::lower::TEST_HOST_WAVE32.set(before);
    let shader = shader.unwrap_or_else(|e| std::panic::resume_unwind(e));
    let syncs = super::lower::test_syncs();
    if validate
        && let Ok(s) = &shader
        && let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        let mut copy = s.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    (shader, syncs)
}

/// Straight code, a group of one console wave and of two: every exchange goes through the
/// pairs taken in turn and drops its second barrier, about half the group barriers (the one
/// that hands host waves their console threads stays), and the DXIL is valid.
#[test]
fn exchanges_taken_in_turn_need_one_group_barrier_each() {
    for threads in [64, 128] {
        let (off, (off_syncs, off_turns)) = emitted(&four_masks(), threads, 0, false, true);
        let (on, (on_syncs, on_turns)) = emitted(&four_masks(), threads, 0, true, true);
        assert!(off.is_ok(), "{threads} threads, one pair: {:?}", off.err());
        assert!(on.is_ok(), "{threads} threads, pairs in turn: {:?}", on.err());
        assert_eq!(off_turns, 0, "{threads} threads: one pair, yet exchanges taken in turn");
        assert!(on_turns >= 4, "{threads} threads: {on_turns} exchanges taken in turn, not the four masks'");
        // each exchange taken in turn has one barrier where it had two
        assert_eq!(off_syncs - on_syncs, on_turns, "{threads} threads: {off_syncs} barriers, then {on_syncs}");
        assert!(2 * on_syncs <= off_syncs + 1, "{threads} threads: {off_syncs} barriers, then {on_syncs}");
    }
}

/// An exchange in a loop: the turn is joined at the loop's header (0 from the way in, the
/// other pair's from the way round), one barrier is dropped, and the DXIL is valid.
#[test]
fn an_exchange_in_a_loop_joins_its_turn_at_the_header() {
    for threads in [64, 128] {
        let (off, (off_syncs, _)) = emitted(&mask_loop(), threads, 0, false, true);
        let (on, (on_syncs, on_turns)) = emitted(&mask_loop(), threads, 0, true, true);
        assert!(off.is_ok(), "{threads} threads, one pair: {:?}", off.err());
        assert!(on.is_ok(), "{threads} threads, pairs in turn: {:?}", on.err());
        assert!(on_turns >= 1, "{threads} threads: the loop's exchange not taken in turn");
        assert_eq!(off_syncs - on_syncs, on_turns, "{threads} threads: {off_syncs} barriers, then {on_syncs}");
    }
}

/// The pairs taken in turn only where the group memory stays within 32 KiB: with 31.5 KiB of
/// the program's own they fit (and the DXIL is valid); with 32 KiB of its own they do not,
/// and the exchanges keep their two barriers. (The latter's DXIL already holds more than
/// 32 KiB, for the pair the exchanges always have: not validated.)
#[test]
fn exchanges_keep_two_barriers_where_group_memory_is_full() {
    let (fits, (_, turns)) = emitted(&four_masks(), 64, 32 * 1024 - 512, true, true);
    assert!(fits.is_ok(), "31.5 KiB: {:?}", fits.err());
    assert!(turns >= 4, "31.5 KiB: {turns} exchanges taken in turn");
    let (full, (on_syncs, turns)) = emitted(&four_masks(), 64, 32 * 1024, true, false);
    assert!(full.is_ok(), "32 KiB: {:?}", full.err());
    assert_eq!(turns, 0, "32 KiB: exchanges taken in turn past the group memory D3D12 allows");
    let (_, (off_syncs, _)) = emitted(&four_masks(), 64, 32 * 1024, false, false);
    assert_eq!(on_syncs, off_syncs, "32 KiB: the barriers differ");
}
