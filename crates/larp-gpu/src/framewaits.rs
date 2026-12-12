//! Where the title's frame stands in the layer, with the card's time
//! summed (`LARP_CARD_TIMES`; nothing otherwise): what the frame line
//! cannot say when no thread and not the card is at its limit.
//!
//! The title's frame is a chain of its own threads:
//! its update thread
//! waits for its render thread, which waits for its submit thread's
//! present and for the card's fence to reach the frame before's value,
//! while the submit thread runs the calls it is posted and waits for the
//! flip event before each present. The layer answers three of those: how
//! long each call of the title's takes ([`call`]), how long the wait for a
//! frame event sleeps ([`slept`]), and how long after the title's signal
//! of a fence the fence has its value ([`signalled`], [`reached`]), which
//! is what the render thread reads from the fence's memory.
//!
//! The title's own waits are semaphores between its threads, and polls
//! with `Sleep`: a spin with `Sleep(0)` on the fence's memory where its
//! render thread ends a frame, and `Sleep(1)` loops where a pool has run
//! out (its transient pages, its command lists, its job slots).
//! The `Sleep` calls are counted by the place in the
//! title that made them ([`title_sleep`]), with the time of the loop
//! around each: how long the render thread stands at the fence, and
//! whether a pool runs out in a frame at all.
//!
//! A place whose loops end, nearly every time, on a sleep in which a fence
//! moved is a poll of fence memory ([`PollPlace`]): its `Sleep(0)` and
//! `Sleep(1)` wait for the next move of any fence instead
//! (`crate::fence::wait_epoch`, a millisecond at most), so the poll
//! neither spins a processor nor oversleeps the fence by a timer tick
//! (`LARP_TITLE_POLL_WAIT=0`: the title's `Sleep` as it asked).
//!
//! When in the frame its threads work is told by what they call: the draws
//! they record and the submissions they make, by the millisecond since the
//! present before ([`happened`]). A stretch of the frame with neither is
//! one in which the title records nothing and submits nothing. What its
//! threads do otherwise is theirs, and is in the sampled profile's shares
//! of a processor by thread.

use std::cell::Cell;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// A call of the title's into the layer that its frame's threads make.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Call {
    /// `ExecuteCommandLists` of a queue.
    Execute,
    /// A queue's `Signal` of a fence.
    Signal,
    /// A queue's `Wait` for a fence.
    Wait,
    /// The present.
    Present,
    /// A wait for a frame event that may not block for a whole interval
    /// (the poll of the origin event that takes the frame's token).
    EventPoll,
    /// A wait for a frame event that blocks (the flip event before each
    /// present).
    EventWait,
}

const CALLS: usize = 6;
const NAMES: [&str; CALLS] = [
    "ExecuteCommandLists",
    "a queue's Signal",
    "a queue's Wait",
    "the present",
    "polls of a frame event",
    "blocking waits for a frame event",
];

/// Something the title's threads do in a frame, placed in the frame by
/// when it happens ([`happened`]).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Then {
    /// A draw or dispatch recorded.
    Draw,
    /// An `ExecuteCommandLists` begun.
    Execute,
}

/// The milliseconds after a present that have a count of their own; what
/// happens later is counted in the last.
const SLICES: usize = 48;

/// Per [`Then`] and per millisecond since the present before: how many
/// since the last report.
static AFTER_PRESENT: [[AtomicU64; SLICES]; 2] = [const { [const { AtomicU64::new(0) }; SLICES] }; 2];

/// When the title's last present began, in [`now`]'s nanoseconds.
static PRESENT_AT: AtomicU64 = AtomicU64::new(0);

/// Nanoseconds since the first look at the clock here.
fn now() -> u64 {
    static FIRST: OnceLock<Instant> = OnceLock::new();
    FIRST.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// `what` happens now.
pub(crate) fn happened(what: Then) {
    if !crate::cardzones::times() {
        return;
    }
    let ms = now().saturating_sub(PRESENT_AT.load(Relaxed)) / 1_000_000;
    AFTER_PRESENT[what as usize][(ms as usize).min(SLICES - 1)].fetch_add(1, Relaxed);
}

/// Per [`Call`] since the last report: calls, their microseconds, the
/// longest one's.
static IN: [[AtomicU64; 3]; CALLS] = [const { [const { AtomicU64::new(0) }; 3] }; CALLS];

/// Since the last report: waits for a frame event that slept, and their
/// microseconds asleep.
static SLEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    /// Whether this thread is inside a call counted here: a call of the
    /// title's that another one makes (the extended form of one) counts
    /// once.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// A call being timed ([`call`]).
pub(crate) struct Timed(Option<(Call, Instant)>);

/// The title made the call `what` on this thread: timed until what this
/// returns is dropped.
pub(crate) fn call(what: Call) -> Timed {
    if !crate::cardzones::times() || INSIDE.replace(true) {
        return Timed(None);
    }
    match what {
        Call::Present => PRESENT_AT.store(now(), Relaxed),
        Call::Execute => happened(Then::Execute),
        _ => {}
    }
    Timed(Some((what, Instant::now())))
}

impl Drop for Timed {
    fn drop(&mut self) {
        let Some((what, since)) = self.0 else { return };
        INSIDE.set(false);
        let us = since.elapsed().as_micros() as u64;
        let sum = &IN[what as usize];
        sum[0].fetch_add(1, Relaxed);
        sum[1].fetch_add(us, Relaxed);
        sum[2].fetch_max(us, Relaxed);
    }
}

/// A wait for a frame event slept `us` microseconds.
pub(crate) fn slept(us: u64) {
    if us > 0 && crate::cardzones::times() {
        SLEPT[0].fetch_add(1, Relaxed);
        SLEPT[1].fetch_add(us, Relaxed);
    }
}

/// The title's signals of fences that have not reached their value, and
/// per fence (its address) since the last report: signals that reached
/// theirs, the microseconds from the signal's call to the value, the
/// longest.
struct Fences {
    pending: Vec<(usize, u64, Instant)>,
    sums: Vec<(usize, [u64; 3])>,
}

static FENCES: Mutex<Fences> = Mutex::new(Fences { pending: Vec::new(), sums: Vec::new() });

/// Signals kept at most: a fence that never takes a value signalled (one
/// released, or moved only by a list's write into its memory) is dropped
/// from the pending ones here.
const PENDING_MOST: usize = 4096;

/// The title called a queue's `Signal` of `fence` to `value`.
pub(crate) fn signalled(fence: usize, value: u64) {
    if !crate::cardzones::times() {
        return;
    }
    let mut fences = FENCES.lock().unwrap_or_else(|e| e.into_inner());
    if fences.pending.len() >= PENDING_MOST {
        fences.pending.clear();
    }
    fences.pending.push((fence, value, Instant::now()));
}

/// `fence` has taken `value`: the title's signals of it up to there have
/// what they asked for.
pub(crate) fn reached(fence: usize, value: u64) {
    if !crate::cardzones::times() {
        return;
    }
    let mut fences = FENCES.lock().unwrap_or_else(|e| e.into_inner());
    let Fences { pending, sums } = &mut *fences;
    pending.retain(|&(f, v, since)| {
        if f != fence || v > value {
            return true;
        }
        let us = since.elapsed().as_micros() as u64;
        let at = sums.iter().position(|s| s.0 == fence).unwrap_or_else(|| {
            sums.push((fence, [0; 3]));
            sums.len() - 1
        });
        let sum = &mut sums[at].1;
        (sum[0], sum[1], sum[2]) = (sum[0] + 1, sum[1] + us, sum[2].max(us));
        false
    });
}

/// The places in the title that call `Sleep`, at most, and one more that
/// sums the calls of any further place (its `at` stays 0).
const PLACES: usize = 256;

/// A place in the title that calls `Sleep` (its offset in the title's
/// image plus one; 0: none yet), and since the last report: its calls,
/// their nanoseconds asleep, the nanoseconds between one call's return
/// and the next from the same place where that was a loop ([`LOOP_GAP`]),
/// and the most milliseconds it asked for.
struct Place {
    at: AtomicUsize,
    sums: [AtomicU64; 4],
}

static SLEEPS: [Place; PLACES + 1] =
    [const { Place { at: AtomicUsize::new(0), sums: [const { AtomicU64::new(0) }; 4] } }; PLACES + 1];

/// The sums of the place `key`, which takes a free one the first time.
fn place(key: usize) -> &'static [AtomicU64; 4] {
    for place in &SLEEPS[..PLACES] {
        let at = match place.at.load(Relaxed) {
            0 => place.at.compare_exchange(0, key, Relaxed, Relaxed).err().unwrap_or(key),
            at => at,
        };
        if at == key {
            return &place.sums;
        }
    }
    &SLEEPS[PLACES].sums
}

/// Two `Sleep` calls from one place on one thread are passes of one loop
/// when the second comes this soon after the first returned: the title's
/// polls test a word and sleep again.
const LOOP_GAP: Duration = Duration::from_micros(100);

/// Per place in the title that calls `Sleep` (as [`SLEEPS`]' `at`): how
/// its loops ended, kept across reports, for whether it polls fence memory.
struct PollPlace {
    at: AtomicUsize,
    /// Loops (two passes or more, [`LOOP_GAP`]) that ended.
    ends: AtomicU32,
    /// Of those, the ones whose last sleep saw a fence move
    /// (`crate::fence::epoch`).
    fence_ends: AtomicU32,
    /// Whether its calls wait for a fence's move ([`title_sleep`]).
    fence_poll: AtomicBool,
}

static POLLS: [PollPlace; PLACES] = [const {
    PollPlace { at: AtomicUsize::new(0), ends: AtomicU32::new(0), fence_ends: AtomicU32::new(0), fence_poll: AtomicBool::new(false) }
}; PLACES];

/// Loop ends a place needs before it is taken for a poll of fence memory.
const POLL_ENDS_MIN: u32 = 16;
/// Past this many loop ends, a place's counts are halved: what it does
/// lately weighs most.
const POLL_ENDS_MOST: u32 = 256;

/// The place `key` of [`POLLS`], which takes a free one the first time;
/// none once all are taken.
fn poll_place(key: usize) -> Option<&'static PollPlace> {
    for place in &POLLS {
        let at = match place.at.load(Relaxed) {
            0 => place.at.compare_exchange(0, key, Relaxed, Relaxed).err().unwrap_or(key),
            at => at,
        };
        if at == key {
            return Some(place);
        }
    }
    None
}

impl PollPlace {
    /// A loop of this place ended; `fence` if a fence moved in its last
    /// sleep (the one after which the title found what it polled). Taken
    /// for a poll of fence memory at three in four such ends, and no
    /// longer below one in two.
    fn ended(&self, fence: bool) {
        let mut ends = self.ends.fetch_add(1, Relaxed) + 1;
        let mut fence_ends = if fence { self.fence_ends.fetch_add(1, Relaxed) + 1 } else { self.fence_ends.load(Relaxed) };
        if ends >= POLL_ENDS_MOST {
            // (Racing threads of one place may halve twice: counts only.)
            ends /= 2;
            fence_ends /= 2;
            self.ends.store(ends, Relaxed);
            self.fence_ends.store(fence_ends, Relaxed);
        }
        if ends < POLL_ENDS_MIN {
            return;
        }
        let was = self.fence_poll.load(Relaxed);
        let now = if was { fence_ends * 2 >= ends } else { fence_ends * 4 >= ends * 3 };
        if now != was {
            self.fence_poll.store(now, Relaxed);
            let at = self.at.load(Relaxed).saturating_sub(1);
            tracing::debug!(
                place = %format!("+{at:#x}"),
                ends,
                fence_ends,
                "title Sleep loop: {}",
                if now { "a poll of fence memory, it waits for a fence's move" } else { "no longer taken for a poll of fence memory" }
            );
        }
    }
}

/// Whether polls of fence memory wait for a fence's move
/// (`LARP_TITLE_POLL_WAIT`, on unless 0).
fn poll_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_TITLE_POLL_WAIT").ok().is_none_or(|value| value.trim() != "0"))
}

/// This thread's last `Sleep` from the title.
#[derive(Clone, Copy)]
struct LastSleep {
    /// Its place (offset plus one), and that place's [`PollPlace`].
    key: usize,
    poll: Option<&'static PollPlace>,
    /// When it returned, and the count of fence moves then.
    returned: Instant,
    seen: u32,
    /// Whether a fence moved while it slept.
    moved: bool,
    /// The passes of its loop so far, it among them.
    passes: u32,
}

thread_local! {
    /// This thread's last `Sleep` from the title.
    static LAST_SLEEP: Cell<Option<LastSleep>> = const { Cell::new(None) };
}

/// The title called `Sleep(ms)` from `at` (the return address's offset in
/// its image; 0: from below it), and `sleep` makes the call. At a place
/// found to poll fence memory, a `Sleep(0)` or `Sleep(1)` waits for the next
/// move of a fence (a millisecond at most) instead.
pub fn title_sleep(at: usize, ms: u32, sleep: impl FnOnce()) {
    let times = crate::cardzones::times();
    let key = at + 1;
    let began = Instant::now();
    let last = LAST_SLEEP.get();
    // Another pass of the loop the last call was a pass of.
    let looping = last.filter(|l| l.key == key && began.duration_since(l.returned) < LOOP_GAP);
    // A loop that ended: its place hears whether a fence moved in its last
    // sleep.
    if looping.is_none()
        && let Some(l) = last
        && l.passes >= 2
        && let Some(poll) = l.poll
    {
        poll.ended(l.moved);
    }
    let poll = match last {
        Some(l) if l.key == key => l.poll,
        _ => poll_place(key),
    };
    let passes = looping.map_or(1, |l| l.passes.saturating_add(1));
    // The count of moves the title's last look at its word saw at least:
    // the one at the return of the pass before, in a loop.
    let seen = looping.map_or_else(crate::fence::epoch, |l| l.seen);
    let sums = times.then(|| place(key));
    if let Some(sums) = sums
        && let Some(l) = looping
    {
        sums[2].fetch_add(began.duration_since(l.returned).as_nanos() as u64, Relaxed);
    }
    if ms <= 1 && poll.is_some_and(|p| p.fence_poll.load(Relaxed)) && poll_wait() {
        crate::fence::wait_epoch(seen, 1);
    } else {
        sleep();
    }
    let returned = Instant::now();
    let now = crate::fence::epoch();
    LAST_SLEEP.set(Some(LastSleep { key, poll, returned, seen: now, moved: now != seen, passes }));
    if let Some(sums) = sums {
        sums[0].fetch_add(1, Relaxed);
        sums[1].fetch_add(returned.duration_since(began).as_nanos() as u64, Relaxed);
        sums[3].fetch_max(u64::from(ms), Relaxed);
    }
}

/// The report's line for the title's `Sleep` calls.
fn sleeps(frames: f64) {
    let mut places: Vec<(usize, [u64; 4])> = SLEEPS
        .iter()
        .filter_map(|p| {
            let sums = p.sums.each_ref().map(|c| c.swap(0, Relaxed));
            (sums[0] > 0).then(|| (p.at.load(Relaxed), sums))
        })
        .collect();
    if places.is_empty() {
        return;
    }
    places.sort_by_key(|p| std::cmp::Reverse(p.1[1] + p.1[2]));
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let all: u64 = places.iter().map(|p| p.1[1] + p.1[2]).sum();
    let named: Vec<String> = places
        .iter()
        .take(12)
        .map(|&(at, [calls, asleep, between, most])| {
            let place = match at {
                0 => "further places".to_owned(),
                1 => "below the title's image".to_owned(),
                at => format!("+{:#x}", at - 1),
            };
            format!(
                "{place} Sleep({most}) {:.1} calls, {:.3} ms asleep, {:.3} ms between the calls of a loop",
                calls as f64 / frames,
                ms(asleep),
                ms(between)
            )
        })
        .collect();
    tracing::info!(
        "the title's own Sleep calls (LARP_CARD_TIMES), per frame over {frames:.0} frames, by the place in the title's image that called (the return address; the heaviest of {} places, {:.2} ms in all of them, threads added up): {}",
        places.len(),
        ms(all),
        named.join("; "),
    );
}

/// Behind the report of the card's time: the sums here since the last
/// report, `frames` being the frames of that time.
pub(crate) fn report(frames: f64) {
    sleeps(frames);
    // A frame's count in each millisecond, as far as the last that has one.
    let by_ms = |what: Then, decimals: usize| {
        let mut counts: Vec<u64> = AFTER_PRESENT[what as usize].iter().map(|c| c.swap(0, Relaxed)).collect();
        counts.truncate(counts.iter().rposition(|&n| n > 0).map_or(0, |last| last + 1));
        counts.iter().map(|&n| format!("{:.decimals$}", n as f64 / frames)).collect::<Vec<_>>().join(" ")
    };
    let (draws, executes) = (by_ms(Then::Draw, 0), by_ms(Then::Execute, 1));
    if !draws.is_empty() {
        tracing::info!(
            "the title's frame by the millisecond after its present (LARP_CARD_TIMES), per frame over {frames:.0} frames, \
             from the first millisecond on (the {SLICES}th has all that came later): draws and dispatches recorded: {draws}; \
             ExecuteCommandLists begun: {executes}",
        );
    }
    let calls: Vec<String> = IN
        .iter()
        .zip(NAMES)
        .filter_map(|(sum, name)| {
            let [n, us, longest] = sum.each_ref().map(|c| c.swap(0, Relaxed));
            (n > 0).then(|| {
                format!("{name} {:.2} ({:.1}, {:.2})", us as f64 / 1e3 / frames, n as f64 / frames, longest as f64 / 1e3)
            })
        })
        .collect();
    let [slept, slept_us] = SLEPT.each_ref().map(|c| c.swap(0, Relaxed));
    let mut sums = std::mem::take(&mut FENCES.lock().unwrap_or_else(|e| e.into_inner()).sums);
    sums.sort_by_key(|s| std::cmp::Reverse(s.1[0]));
    let fences: Vec<String> = sums
        .iter()
        .map(|&(fence, [n, us, longest])| {
            format!(
                "{fence:#x} {:.1} a frame, {:.2} ms on average, {:.2} at most",
                n as f64 / frames,
                us as f64 / 1e3 / n.max(1) as f64,
                longest as f64 / 1e3
            )
        })
        .collect();
    if calls.is_empty() && fences.is_empty() {
        return;
    }
    tracing::info!(
        "the title's frame in the layer (LARP_CARD_TIMES), per frame over {frames:.0} frames: its calls as ms inside (calls a \
         frame, the longest in ms): {}; of the waits for a frame event {:.1} a frame slept, {:.2} ms; from the title's signal \
         of a fence to the fence's value: {}",
        calls.join("; "),
        slept as f64 / frames,
        slept_us as f64 / 1e3 / frames,
        if fences.is_empty() { "none signalled".to_owned() } else { fences.join("; ") },
    );
}
