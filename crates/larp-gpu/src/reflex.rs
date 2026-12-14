//! Reflex (NVIDIA's low latency mode): the driver holds the title's update
//! thread at the start of a game tick until the card can take the frame that
//! tick makes, so the frame's input is read as late as it can be and no
//! frame waits in the queue behind another.
//!
//! The driver needs two things from an application: a call in which it may
//! sleep, just before a frame's simulation reads its input, and markers that
//! say where a frame's simulation, its submission and its present begin and
//! end, each with the frame's number. The title has neither (a console has
//! no such driver), so the layer gives both from what it knows of the
//! title's frame:
//!
//! - The sleep and the simulation's markers stand around the title's
//!   in-game tick (`larp_game::hooks::Hooks::ingame_tick`), on its update
//!   thread: the tick runs the job graph that reads the pads, updates the
//!   game, then waits for the render thread and builds the frame's draws.
//! - The submission begins where the title's submit thread begins a frame
//!   (the origin event, [`crate::frame`]) and ends at its present; the
//!   present's markers stand around the layer's present of it. With frame
//!   generation that is where the frame is handed over: the driver puts the
//!   number on the swap chain's next present, whichever picture that shows.
//!
//! A frame's number is given at its tick and has to stand on its present,
//! which another thread makes a tick or two later. It goes there with the
//! frame, by the three places where the title hands a frame on:
//!
//! - The update thread flips the frame heaps once in the tick, when the
//!   render thread has finished the frame before and before it is let into
//!   this one ([`frame_built`]): the tick's number waits there for the
//!   render thread. A number still waiting from an earlier flip is of a
//!   frame the render thread never began.
//! - The render thread begins a frame by posting its token item to the
//!   submit thread ([`frame_posted`], `Hooks::post_frame_token`): the
//!   number joins a queue in the items' order, or with no number waiting
//!   (a frame no tick built: the loading screen) a new one does.
//! - The submit thread runs that item as the origin event and takes the
//!   queue's oldest number; the present that follows carries it.
//!
//! A tick that builds no frame (a change of the game's state) marks a
//! simulation whose number no present takes.
//!
//! The calls are NVAPI's (`nvapi64.dll`): the driver's own on Windows, and
//! under Proton dxvk-nvapi's, which hands them to vkd3d-proton's low latency
//! device (`VK_NV_low_latency2`). dxvk-nvapi numbers the frames anew in the
//! order it first sees each; vkd3d-proton takes the number 0 as none,
//! expects the presents' numbers to rise, and gives each submission the
//! lowest number of a simulation start above the last present's end. Numbers
//! from one counter, first marked at their ticks and presented in the ticks'
//! order, meet all of it; where frames of ticks and frames of none mix (into
//! and out of the loading screen) a present can come out of order, and
//! vkd3d-proton then leaves it without a number.
//!
//! The mode is asked for ([`set`]: off, on, or on with boost, which also
//! holds the card at its highest clock whatever the load) by the layer's
//! settings, at the start and from its menu while the title runs. What is
//! asked for is given to the driver by the title's thread that next comes
//! to a tick, an origin event or a present, so these calls are first made
//! where the host device is sure to be there. Under Proton NVAPI is not
//! loaded at all while the mode stays off; on Windows the driver profile
//! has loaded it before the device (`crate::nvprofile`).

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use windows::core::Interface;

/// NVAPI's functions, by their numbers for `nvapi_QueryInterface`.
const INITIALIZE: u32 = 0x0150_E828;
const SET_SLEEP_MODE: u32 = 0xAC1C_A9E0;
const SLEEP: u32 = 0x852C_D1D2;
const SET_LATENCY_MARKER: u32 = 0xD998_4C05;

/// `NV_SET_SLEEP_MODE_PARAMS_V1`.
#[repr(C)]
struct SleepMode {
    version: u32,
    low_latency: u8,
    boost: u8,
    /// The shortest frame the driver's sleep allows, 0 for no limit.
    minimum_interval_us: u32,
    use_markers: u8,
    use_min_queue_time: u8,
    reserved: [u8; 30],
}

/// `NV_LATENCY_MARKER_PARAMS_V1`.
#[repr(C)]
struct Marker {
    version: u32,
    frame: u64,
    kind: u32,
    reserved0: u64,
    reserved: [u8; 56],
}

const _: () = assert!(size_of::<SleepMode>() == 44 && size_of::<Marker>() == 88);

/// A structure's version word: its size, and version 1 above it.
pub(crate) const fn version<T>() -> u32 {
    size_of::<T>() as u32 | 1 << 16
}

/// `NV_LATENCY_MARKER_TYPE`.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Kind {
    SimulationStart = 0,
    SimulationEnd = 1,
    SubmitStart = 2,
    SubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
}

struct Api {
    /// The host device (it lives as long as the process), as NVAPI takes it.
    device: usize,
    set_sleep_mode: unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32,
    sleep: unsafe extern "C" fn(*mut c_void) -> i32,
    marker: unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32,
}

/// What the driver's low latency mode is asked to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    On = 1,
    /// On, and the card held at its highest clock.
    Boost = 2,
}

/// NVAPI's calls, or why there are none; looked for when the mode is first
/// asked to be on.
static API: OnceLock<Result<Api, String>> = OnceLock::new();
/// The mode asked for, the one last given to the driver (`NONE` before the
/// first), and whether the driver has the mode on.
static WANTED: AtomicU8 = AtomicU8::new(Mode::On as u8);
static GIVEN: AtomicU8 = AtomicU8::new(NONE);
static ACTIVE: AtomicBool = AtomicBool::new(false);
const NONE: u8 = u8::MAX;
/// The frame limit last given to the driver with the mode, in microseconds
/// a frame (0: none; `NO_LIMIT` before the first).
static GIVEN_LIMIT: AtomicU32 = AtomicU32::new(NO_LIMIT);
const NO_LIMIT: u32 = u32::MAX;
/// The frames shown to each of the title's that [`GIVEN_LIMIT`] was divided
/// by (1: none), for [`limiting`] to judge a sleep stale by the title's own
/// frame.
static GIVEN_FG_MULT: AtomicU32 = AtomicU32::new(1);

/// `LARP_REFLEX_LIMITER=0` keeps Reflex's own frame limiter off: the
/// title's frame cap is then kept by the layer's clock (`crate::frame`) alone.
fn limiter_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::enabled_by_default("LARP_REFLEX_LIMITER"))
}

/// The frame limit to give with mode `wanted`: the title's frame cap
/// (`cap_us`, its frame interval) while the mode is on and the limiter
/// `enabled`, else none.
///
/// Streamline's limit (`sl::ReflexOptions::frameLimitUs`) is of the frames
/// shown, the generated ones with the title's: with DLSS frame generation
/// showing `fg_mult` frames to each of the title's, the title's cap is
/// divided by it (45 fps with 3x: 7407 us, 135 shown a second). Given
/// undivided, it held the title to a third of its cap. While DLSS-G is
/// asked for and not yet generating (`dlss_starting`), the multiplier is
/// not known: no limit then, and the layer's clock paces.
fn limit_for(wanted: u8, enabled: bool, cap_us: u32, fg_mult: u32, dlss_starting: bool) -> u32 {
    if wanted == Mode::Off as u8 || !enabled || cap_us == 0 || dlss_starting {
        0
    } else {
        (cap_us / fg_mult.max(1)).max(1)
    }
}

/// The frames shown to each of the title's that Streamline's frame limit
/// counts (1 without DLSS frame generation; FSR's runs outside Streamline,
/// whose limit then counts the title's frames alone), and whether DLSS-G is
/// asked for through Streamline and generates nothing yet.
fn fg_now() -> (u32, bool) {
    if !crate::streamline::active() {
        return (1, false);
    }
    let generated = crate::dlssfg::generated_each();
    match crate::dlssfg::running() {
        Some(crate::dlssfg::Generator::Dlss) if generated > 0 => (1 + generated, false),
        Some(crate::dlssfg::Generator::Fsr) => (1, false),
        _ => (1, generated == 0 && crate::dlssfg::dlss_wanted()),
    }
}

/// The frame limit to give with mode `wanted`, and the multiplier of frame
/// generation it was divided by.
fn limit_wanted(wanted: u8) -> (u32, u32) {
    let (fg_mult, dlss_starting) = fg_now();
    (limit_for(wanted, limiter_enabled(), crate::frame::cap_interval_us(), fg_mult, dlss_starting), fg_mult)
}

/// When Reflex's sleep last returned (microseconds since [`epoch`], 0:
/// never), for [`limiting`].
static SLEPT_AT_US: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn now_us() -> u64 {
    epoch().elapsed().as_micros() as u64 + 1
}

/// Whether Reflex's frame limit `limit_us` (of shown frames, `fg_mult` to
/// each of the title's), with its last sleep at `slept_at_us` and the time
/// now `now_us`, paces the title: given, and a sleep within four of the
/// title's frames (at least 100 ms). Reflex sleeps once a game tick, so
/// staleness is judged by the title's frame, not the shown one. Without game
/// ticks (a loading screen) Reflex does not sleep, and the layer's clock
/// paces again.
fn limiting_at(limit_us: u32, fg_mult: u32, slept_at_us: u64, now_us: u64) -> bool {
    if limit_us == 0 || limit_us == NO_LIMIT || slept_at_us == 0 {
        return false;
    }
    let title_frame_us = u64::from(limit_us) * u64::from(fg_mult.max(1));
    let stale_after = (title_frame_us * 4).max(100_000);
    now_us.saturating_sub(slept_at_us) <= stale_after
}

/// Whether Reflex's own frame limiter paces the title's frames now: the
/// driver has the mode on with the title's frame cap as its limit (divided
/// by frame generation's multiplier through Streamline), and its sleep
/// before the game tick ran lately. `crate::frame` then lets the flip wait
/// end at once, so the one pacer is Reflex's.
pub(crate) fn limiting() -> bool {
    ACTIVE.load(Relaxed)
        && limiting_at(
            GIVEN_LIMIT.load(Relaxed),
            GIVEN_FG_MULT.load(Relaxed),
            SLEPT_AT_US.load(Relaxed),
            now_us(),
        )
}

/// Asks for `mode`, from any thread at any time.
pub fn set(mode: Mode) {
    WANTED.store(mode as u8, Relaxed);
}

/// For the settings menu: how the mode stands now.
pub fn status() -> String {
    let wanted = WANTED.load(Relaxed);
    if crate::xefg::on() && !reflex_with_xefg() {
        return if wanted != Mode::Off as u8 {
            "Paused while XeSS frame generation uses Intel XeLL.".to_owned()
        } else {
            String::new()
        };
    }
    if GIVEN.load(Relaxed) != wanted {
        return "Given to the driver at the title's next frame.".to_owned();
    }
    match API.get() {
        Some(Err(why)) if wanted != Mode::Off as u8 => format!("Not there: {why}."),
        _ if wanted != Mode::Off as u8 && !ACTIVE.load(Relaxed) => "The driver refused the mode.".to_owned(),
        _ => String::new(),
    }
}

/// `LARP_REFLEX_WITH_XEFG=1` overrides the automatic pause of NVAPI Reflex while
/// Intel XeSS Frame Generation (which runs its own XeLL pacer and doubles DXGI
/// presents) is active.
fn reflex_with_xefg() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_REFLEX_WITH_XEFG").is_some_and(|v| v == "1"))
}

/// Where the calls go: Streamline's where it is set up
/// (`crate::streamline`: DLSS frame generation needs Reflex to go through
/// it), else NVAPI's.
#[derive(Clone, Copy)]
enum Backend {
    Nvapi(&'static Api),
    Streamline,
}

/// Effective Reflex mode:
/// - While Intel XeSS FG is active (running its own XeLL pacer on a proxy swap
///   chain), pause raw NVAPI Reflex so the two sleepers do not fight over
///   mismatched DXGI present counts (#224).
/// - While NVIDIA DLSS Frame Generation through Streamline is enabled, promote
///   `Off` to `On` because DLSS-G requires Reflex.
fn wanted_now() -> u8 {
    let wanted = WANTED.load(Relaxed);
    if crate::xefg::on() && !reflex_with_xefg() {
        if wanted != Mode::Off as u8 {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!(
                    "Reflex: paused while XeSS frame generation uses Intel XeLL (set LARP_REFLEX_WITH_XEFG=1 to force both)"
                );
            }
        }
        return Mode::Off as u8;
    }
    if wanted == Mode::Off as u8 && crate::streamline::active() && crate::dlssfg::dlss_wanted() {
        Mode::On as u8
    } else {
        wanted
    }
}

/// The calls while the mode is on. A change of what is asked for is given
/// to the driver first.
fn api() -> Option<Backend> {
    let wanted = wanted_now();
    let (limit, fg_mult) = limit_wanted(wanted);
    if GIVEN.load(Relaxed) != wanted || GIVEN_LIMIT.load(Relaxed) != limit {
        give(wanted, limit, fg_mult);
    }
    if !ACTIVE.load(Relaxed) {
        return None;
    }
    if crate::streamline::active() {
        return Some(Backend::Streamline);
    }
    API.get()?.as_ref().ok().map(Backend::Nvapi)
}

/// The frame the present being made carries (0: none), for its constants
/// (`crate::dlssfg`, with Streamline).
static PRESENTING: AtomicU64 = AtomicU64::new(0);

pub(crate) fn presenting_frame() -> u64 {
    PRESENTING.load(Relaxed)
}

/// Gives the mode asked for to the driver: one thread at a time.
#[cold]
fn give(wanted: u8, limit: u32, fg_mult: u32) {
    static GIVING: Mutex<()> = Mutex::new(());
    let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    if GIVEN.load(Relaxed) == wanted && GIVEN_LIMIT.load(Relaxed) == limit {
        return;
    }
    let on = wanted != Mode::Off as u8;
    if crate::streamline::active() {
        // Through Streamline, whose markers DLSS-G needs whatever the mode:
        // they are given with the mode off too.
        let given = crate::streamline::reflex_mode_limited(u32::from(wanted), limit);
        let mode = [Mode::Off, Mode::On, Mode::Boost][usize::from(wanted.min(2))];
        if !given {
            tracing::warn!("Reflex: Streamline refused the mode; no sleep and no markers");
        } else if fg_mult > 1 && limit != 0 {
            tracing::info!(
                ?mode,
                frame_limit_us = limit,
                fg_mult,
                title_frame_limit_us = u64::from(limit) * u64::from(fg_mult),
                "Reflex: through Streamline; the update thread sleeps before each game tick as it says (with a \
                 frame limit, Reflex's sleep is the title's one pacer; the limit counts shown frames, so the \
                 title's cap is divided by DLSS frame generation's {fg_mult}x)"
            );
        } else {
            tracing::info!(
                ?mode,
                frame_limit_us = limit,
                "Reflex: through Streamline; the update thread sleeps before each game tick as it says (with a \
                 frame limit, Reflex's sleep is the title's one pacer)"
            );
        }
        ACTIVE.store(given, Relaxed);
        // What was asked, given or not (`limiting` asks ACTIVE too): a
        // refusal is not asked again at every call.
        GIVEN_FG_MULT.store(fg_mult.max(1), Relaxed);
        GIVEN_LIMIT.store(limit, Relaxed);
        GIVEN.store(wanted, Relaxed);
        return;
    }
    // Off with NVAPI never loaded: nothing to tell the driver.
    let api = if on { Some(API.get_or_init(load)) } else { API.get() };
    let active = match api {
        None => false,
        Some(Err(why)) => {
            if on {
                tracing::info!("Reflex: not available: {why}");
            }
            false
        }
        Some(Ok(api)) => {
            let boost = wanted == Mode::Boost as u8;
            let mut mode = SleepMode {
                version: version::<SleepMode>(),
                low_latency: u8::from(on),
                boost: u8::from(boost),
                minimum_interval_us: if on { limit } else { 0 },
                use_markers: 1,
                use_min_queue_time: 0,
                reserved: [0; 30],
            };
            // SAFETY: the host device and a structure of the version it
            // names. The mode is the device's: a swap chain made later
            // takes it.
            let status = unsafe { (api.set_sleep_mode)(api.device as *mut c_void, &mut mode) };
            if status != 0 {
                tracing::warn!(status, "Reflex: NvAPI_D3D_SetSleepMode refused the low latency mode (status -3: the driver has none)");
                false
            } else if on {
                tracing::info!(
                    boost,
                    frame_limit_us = limit,
                    "Reflex: low latency mode on; the update thread sleeps before each game tick for as long as the driver says (with a frame limit, Reflex's sleep is the title's one pacer)"
                );
                true
            } else {
                tracing::info!("Reflex: low latency mode off");
                false
            }
        }
    };
    ACTIVE.store(active, Relaxed);
    // NVAPI's limit is of the title's frames: nothing divided it.
    GIVEN_FG_MULT.store(1, Relaxed);
    GIVEN_LIMIT.store(limit, Relaxed);
    GIVEN.store(wanted, Relaxed);
}

/// NVAPI's one export, which takes a function's number and returns the
/// function or null.
pub(crate) type Query = unsafe extern "C" fn(u32) -> *mut c_void;

/// NVAPI (`nvapi64.dll`), loaded and initialised: its export, for this
/// module's calls and the driver profile's (`crate::nvprofile`). `Err`
/// where the library or its driver is not there.
pub(crate) fn interface() -> Result<Query, String> {
    static QUERY: OnceLock<Result<Query, String>> = OnceLock::new();
    QUERY
        .get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
            let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
            // SAFETY: a terminated name.
            let module = unsafe { LoadLibraryW(name.as_ptr()) };
            if module.is_null() {
                return Err("no nvapi64.dll: the card's driver is not NVIDIA's".into());
            }
            // SAFETY: a loaded module and a terminated name.
            let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }
                .ok_or("nvapi64.dll has no nvapi_QueryInterface")?;
            // SAFETY: the export is of that signature.
            let query: Query = unsafe { std::mem::transmute(query) };
            // SAFETY: as above.
            let initialize = unsafe { query(INITIALIZE) };
            if initialize.is_null() {
                return Err("NVAPI has no NvAPI_Initialize".into());
            }
            // SAFETY: NVAPI's initialisation, which takes nothing.
            let status = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(initialize)() };
            if status != 0 {
                return Err(format!("NvAPI_Initialize: status {status}"));
            }
            Ok(query)
        })
        .clone()
}

fn load() -> Result<Api, String> {
    let host = crate::host::host().ok_or("no host device")?;
    if !larp_shader::emit::host_nvidia() {
        return Err("Reflex requires an NVIDIA adapter".to_owned());
    }
    let query = interface()?;
    let find = |id: u32, name: &str| {
        // SAFETY: NVAPI's export ([`Query`]).
        let f = unsafe { query(id) };
        if f.is_null() { Err(format!("NVAPI has no {name}")) } else { Ok(f) }
    };
    // SAFETY: each is NVAPI's function of that number, with its signature
    // from NVAPI's header.
    let (set_sleep_mode, sleep, marker) = unsafe {
        (
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32>(find(
                SET_SLEEP_MODE,
                "NvAPI_D3D_SetSleepMode",
            )?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> i32>(find(SLEEP, "NvAPI_D3D_Sleep")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32>(find(
                SET_LATENCY_MARKER,
                "NvAPI_D3D_SetLatencyMarker",
            )?),
        )
    };
    Ok(Api { device: host.device.as_raw() as usize, set_sleep_mode, sleep, marker })
}

/// The counter the frames' numbers come from (the first is 1).
static LAST: AtomicU64 = AtomicU64::new(0);

fn number() -> u64 {
    LAST.fetch_add(1, Relaxed) + 1
}

/// The frame of the tick being run (only the update thread ticks), and the
/// last one whose heaps flipped.
static TICK: AtomicU64 = AtomicU64::new(0);
static FLIPPED: AtomicU64 = AtomicU64::new(0);

/// The frame the update thread has built and the render thread has not
/// begun, 0 for none.
static BUILT: AtomicU64 = AtomicU64::new(0);

/// A frame's number, and whether a tick gave it.
type Frame = (u64, bool);

/// Frames whose token item the render thread has posted and the submit
/// thread has not run, oldest first, and the frame the submit thread is in.
#[derive(Default)]
struct Submitting {
    posted: VecDeque<Frame>,
    current: Option<Frame>,
}

/// The render thread ends a frame only when the submit thread has made the
/// present before last (one present is in flight), so more posted frames
/// than this are of items that did not come to the origin event.
const POSTED: usize = 4;

fn submitting() -> std::sync::MutexGuard<'static, Submitting> {
    static SUBMITTING: OnceLock<Mutex<Submitting>> = OnceLock::new();
    SUBMITTING.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
}

/// Since the last line: sleeps, their microseconds and the longest; presents
/// that carried a tick's number and those that carried their own; built
/// frames the render thread did not begin and posted ones the submit thread
/// did not; calls NVAPI refused.
static SLEEPS: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
static OF_A_TICK: AtomicU64 = AtomicU64::new(0);
static OF_THEIR_OWN: AtomicU64 = AtomicU64::new(0);
static NOT_BEGUN: AtomicU64 = AtomicU64::new(0);
static NOT_RUN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn mark(api: Backend, frame: u64, kind: Kind) {
    let given = match api {
        Backend::Streamline => crate::streamline::marker(kind as u32, frame),
        Backend::Nvapi(api) => {
            let mut marker = Marker { version: version::<Marker>(), frame, kind: kind as u32, reserved0: 0, reserved: [0; 56] };
            // SAFETY: the host device and a structure of the version it names.
            unsafe { (api.marker)(api.device as *mut c_void, &mut marker) == 0 }
        }
    };
    if !given {
        REFUSED.fetch_add(1, Relaxed);
    }
}

/// The title's update thread is about to run a game tick: the driver's
/// sleep, then the simulation of a new frame begins.
pub fn tick_begin() {
    let Some(api) = api() else { return };
    // Numbered first: Streamline's sleep is for the frame about to begin.
    let frame = number();
    {
        let _zone = larp_tracy::zone!("Reflex: the driver's sleep before the game tick");
        let before = Instant::now();
        let slept_ok = match api {
            Backend::Streamline => crate::streamline::reflex_sleep(frame),
            // SAFETY: the host device.
            Backend::Nvapi(api) => unsafe { (api.sleep)(api.device as *mut c_void) == 0 },
        };
        if slept_ok {
            SLEPT_AT_US.store(now_us(), Relaxed);
        } else {
            REFUSED.fetch_add(1, Relaxed);
        }
        let slept = before.elapsed().as_micros() as u64;
        crate::host::note_hitch_us(crate::host::HITCH_REFLEX, slept);
        SLEEPS.fetch_add(1, Relaxed);
        SLEPT_US.fetch_add(slept, Relaxed);
        LONGEST_US.fetch_max(slept, Relaxed);
    }
    TICK.store(frame, Relaxed);
    mark(api, frame, Kind::SimulationStart);
}

/// The game tick [`tick_begin`] opened has returned.
pub fn tick_end() {
    let frame = TICK.swap(0, Relaxed);
    if frame != 0
        && let Some(api) = api()
    {
        mark(api, frame, Kind::SimulationEnd);
    }
}

/// The update thread flips the frame heaps: the tick it is in has a frame
/// for the render thread. Outside a tick (the title's start and end) and at
/// a tick's second flip, nothing.
pub fn frame_built() {
    let frame = TICK.load(Relaxed);
    if frame != 0 {
        if FLIPPED.swap(frame, Relaxed) != frame && BUILT.swap(frame, Relaxed) != 0 {
            NOT_BEGUN.fetch_add(1, Relaxed);
        }
    }
}

/// The render thread posts a frame's token item, with the token the frame's
/// record has: 0 for a new frame, whose item the submit thread runs as the
/// origin event. A record that has its token is shown again with no origin
/// event; its present takes a number of its own.
pub fn frame_posted(token: u64) {
    let built = BUILT.swap(0, Relaxed);
    if token != 0 {
        NOT_BEGUN.fetch_add(u64::from(built != 0), Relaxed);
        return;
    }
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let frame = if built != 0 { (built, true) } else { (number(), false) };
    let mut submitting = submitting();
    submitting.posted.push_back(frame);
    while submitting.posted.len() > POSTED {
        submitting.posted.pop_front();
        NOT_RUN.fetch_add(1, Relaxed);
    }
}

/// The title's submit thread begins a frame at the origin event: the oldest
/// posted one, or with none posted one of its own.
pub(crate) fn submit_begin() {
    let Some(api) = api() else { return };
    let frame = {
        let mut submitting = submitting();
        let frame = submitting.posted.pop_front().unwrap_or_else(|| (number(), false));
        submitting.current = Some(frame);
        frame.0
    };
    mark(api, frame, Kind::SubmitStart);
}

/// The title presents: the frame its submission ends and its present
/// begins with, for [`present_end`]; 0 without the mode.
pub(crate) fn present_begin() -> u64 {
    let Some(api) = api() else { return 0 };
    let (frame, ticked) = submitting().current.take().unwrap_or_else(|| (number(), false));
    if ticked { &OF_A_TICK } else { &OF_THEIR_OWN }.fetch_add(1, Relaxed);
    mark(api, frame, Kind::SubmitEnd);
    mark(api, frame, Kind::PresentStart);
    PRESENTING.store(frame, Relaxed);
    frame
}

/// The present [`present_begin`] opened has been made.
pub(crate) fn present_end(frame: u64) {
    PRESENTING.store(0, Relaxed);
    if frame != 0
        && let Some(api) = api()
    {
        mark(api, frame, Kind::PresentEnd);
    }
}

/// The log's line of what was counted since the last, while the mode is on.
pub(crate) fn line() {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let sleeps = SLEEPS.swap(0, Relaxed);
    let slept = SLEPT_US.swap(0, Relaxed);
    tracing::debug!(
        "Reflex since the last line: {} sleeps before a game tick, {:.1} ms on average, the longest {:.1} ms; presents with a tick's frame number {} and with one of their own {}; built frames the render thread did not begin {} and posted ones the submit thread did not {}; calls refused {}",
        sleeps,
        slept as f64 / 1e3 / sleeps.max(1) as f64,
        LONGEST_US.swap(0, Relaxed) as f64 / 1e3,
        OF_A_TICK.swap(0, Relaxed),
        OF_THEIR_OWN.swap(0, Relaxed),
        NOT_BEGUN.swap(0, Relaxed),
        NOT_RUN.swap(0, Relaxed),
        REFUSED.swap(0, Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::{Mode, NO_LIMIT, limit_for, limiting_at};

    #[test]
    fn the_frame_cap_is_given_as_reflex_limit_only_with_the_mode_on() {
        let cap = 33_333;
        assert_eq!(limit_for(Mode::On as u8, true, cap, 1, false), cap);
        assert_eq!(limit_for(Mode::Boost as u8, true, cap, 1, false), cap);
        assert_eq!(limit_for(Mode::Off as u8, true, cap, 1, false), 0);
        // LARP_REFLEX_LIMITER=0.
        assert_eq!(limit_for(Mode::On as u8, false, cap, 1, false), 0);
        // No cap set yet.
        assert_eq!(limit_for(Mode::On as u8, true, 0, 1, false), 0);
    }

    #[test]
    fn no_limit_with_the_mode_off_the_limiter_off_or_no_cap_whatever_frame_generation() {
        for fg_mult in [1, 2, 3, 4] {
            for starting in [false, true] {
                assert_eq!(limit_for(Mode::Off as u8, true, 22_222, fg_mult, starting), 0);
                assert_eq!(limit_for(Mode::On as u8, false, 22_222, fg_mult, starting), 0);
                assert_eq!(limit_for(Mode::Boost as u8, false, 22_222, fg_mult, starting), 0);
                assert_eq!(limit_for(Mode::On as u8, true, 0, fg_mult, starting), 0);
            }
        }
    }

    #[test]
    fn without_dlss_frame_generation_the_cap_is_given_whole() {
        // No frame generation, or FSR's (outside Streamline): a multiplier
        // of 1. A multiplier of 0 is taken as 1.
        for cap in [16_667, 22_222, 33_333] {
            assert_eq!(limit_for(Mode::On as u8, true, cap, 1, false), cap);
            assert_eq!(limit_for(Mode::Boost as u8, true, cap, 1, false), cap);
            assert_eq!(limit_for(Mode::On as u8, true, cap, 0, false), cap);
        }
    }

    #[test]
    fn with_dlss_frame_generation_the_cap_is_divided_by_the_frames_shown() {
        // 2x: 45 fps of the title, 90 shown.
        assert_eq!(limit_for(Mode::On as u8, true, 22_222, 2, false), 11_111);
        assert_eq!(limit_for(Mode::On as u8, true, 16_667, 2, false), 8_333);
        // 3x: 45 fps of the title, 135 shown; 60 fps, 180 shown.
        assert_eq!(limit_for(Mode::On as u8, true, 22_222, 3, false), 7_407);
        assert_eq!(limit_for(Mode::On as u8, true, 16_667, 3, false), 5_555);
        assert_eq!(limit_for(Mode::Boost as u8, true, 16_667, 3, false), 5_555);
        // 4x: 45 fps of the title, 180 shown; 60 fps, 240 shown.
        assert_eq!(limit_for(Mode::On as u8, true, 22_222, 4, false), 5_555);
        assert_eq!(limit_for(Mode::On as u8, true, 16_667, 4, false), 4_166);
        // A cap too small to divide is still a limit.
        assert_eq!(limit_for(Mode::On as u8, true, 2, 4, false), 1);
    }

    #[test]
    fn while_dlss_frame_generation_starts_no_undivided_limit_is_given() {
        for mode in [Mode::On, Mode::Boost] {
            for cap in [16_667, 22_222, 33_333] {
                assert_eq!(limit_for(mode as u8, true, cap, 1, true), 0);
            }
        }
    }

    #[test]
    fn reflex_paces_only_while_it_sleeps() {
        let limit = 16_667;
        assert!(limiting_at(limit, 1, 1_000, 1_000 + 16_667));
        assert!(limiting_at(limit, 1, 1_000, 1_000 + 100_000));
        // No sleep for a while (a loading screen): the clock paces again.
        assert!(!limiting_at(limit, 1, 1_000, 1_000 + 100_001));
        // Never slept, no limit given, or none yet.
        assert!(!limiting_at(limit, 1, 0, 5));
        assert!(!limiting_at(0, 1, 1_000, 1_001));
        assert!(!limiting_at(NO_LIMIT, 1, 1_000, 1_001));
        assert!(!limiting_at(0, 3, 1_000, 1_001));
        assert!(!limiting_at(NO_LIMIT, 3, 1_000, 1_001));
        // At 20 fps four frames are 200 ms.
        assert!(limiting_at(50_000, 1, 1_000, 1_000 + 200_000));
    }

    #[test]
    fn a_divided_limit_is_judged_stale_by_the_titles_frame() {
        // 60 fps of the title with 3x: a limit of 5555 us; still at least
        // 100 ms.
        assert!(limiting_at(5_555, 3, 1_000, 1_000 + 100_000));
        assert!(!limiting_at(5_555, 3, 1_000, 1_000 + 100_001));
        // 15 fps of the title with 4x: a limit of 16666 us, the title's frame
        // 66.7 ms, four of them 266.6 ms (not 100 ms).
        assert!(limiting_at(16_666, 4, 1_000, 1_000 + 266_000));
        assert!(!limiting_at(16_666, 4, 1_000, 1_000 + 266_665));
        // A multiplier of 0 is taken as 1.
        assert!(limiting_at(50_000, 0, 1_000, 1_000 + 200_000));
    }
}
