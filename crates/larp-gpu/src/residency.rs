//! Asynchronous paging for committed, read-only textures.
//! Adapted from iPixzl/larp, a0267cf.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

// Committed read-only textures can be created before paging completes.
// Submitted lists wait on the GPU. A descriptor rewritten in place may
// already be visible to an earlier list, so its writer waits on the CPU.
// Placed resources stay under their heap's existing residency policy.
//
// New textures are staged, not enqueued one by one: the staged batch goes
// to the paging queue in one `EnqueueMakeResident`, which signals one
// shared fence at a value that grows by one a batch, when a queue next
// submits ([`execute`]), when a view of a staged texture is written
// ([`settle`]), or once [`BATCH_CAP`] textures are staged ([`enqueue`]).
// A queue then waits once, for the latest batch, if it has not already.

/// Staged textures that send the batch from [`enqueue`] itself, so a
/// burst of creation with no submission still starts paging.
const BATCH_CAP: usize = 256;

/// [`Tracker::tracked`] value of a texture staged but not yet enqueued
/// (batch values start at 1).
const STAGED_VALUE: u64 = 0;

/// Textures sent to the paging queue together. Their references are kept
/// until the shared fence reaches `value`.
struct Batch<O> {
    value: u64,
    keys: Vec<usize>,
    objects: Vec<O>,
}

/// The paging state, free of D3D12 so that it can be tested: `O` is the
/// pageable kept alive (`Option<ID3D12Pageable>`, as `EnqueueMakeResident`
/// takes it).
struct Tracker<O> {
    /// Raw resource pointers of [`Tracker::staged`], in step.
    staged_keys: Vec<usize>,
    staged: Vec<O>,
    /// Staged, or taken by a flush that has yet to commit or abandon them.
    unflushed: usize,
    /// The last batch value handed out (values are never reused).
    next: u64,
    /// The last batch value enqueued successfully.
    latest: u64,
    /// Committed batches by increasing value.
    inflight: VecDeque<Batch<O>>,
    /// Raw resource pointer to the value of its batch, or [`STAGED_VALUE`].
    /// An entry lives no longer than the reference kept for it, so the
    /// pointer cannot be reused by another resource meanwhile.
    tracked: HashMap<usize, u64>,
}

impl<O> Tracker<O> {
    fn new() -> Self {
        Tracker {
            staged_keys: Vec::new(),
            staged: Vec::new(),
            unflushed: 0,
            next: 0,
            latest: 0,
            inflight: VecDeque::new(),
            tracked: HashMap::new(),
        }
    }

    /// Stages a texture; the number now staged.
    fn stage(&mut self, key: usize, object: O) -> usize {
        let before = self.tracked.insert(key, STAGED_VALUE);
        debug_assert!(before.is_none(), "residency: a texture staged twice");
        self.staged_keys.push(key);
        self.staged.push(object);
        self.unflushed += 1;
        self.staged.len()
    }

    /// The staged textures, as the next batch. Callers serialize take and
    /// commit/abandon ([`FLUSH`]), so batches commit in value order.
    fn take(&mut self) -> Option<Batch<O>> {
        if self.staged.is_empty() {
            return None;
        }
        self.next += 1;
        Some(Batch {
            value: self.next,
            keys: std::mem::take(&mut self.staged_keys),
            objects: std::mem::take(&mut self.staged),
        })
    }

    /// The paging queue took `batch`.
    fn commit(&mut self, batch: Batch<O>) {
        for key in &batch.keys {
            if let Some(v) = self.tracked.get_mut(key) {
                *v = batch.value;
            }
        }
        self.unflushed -= batch.keys.len();
        self.latest = self.latest.max(batch.value);
        debug_assert!(self.inflight.back().is_none_or(|b| b.value < batch.value));
        self.inflight.push_back(batch);
    }

    /// The paging queue refused `batch` (it was made resident otherwise):
    /// no longer tracked. Its references, to release outside the lock.
    fn abandon(&mut self, batch: Batch<O>) -> Vec<O> {
        for key in &batch.keys {
            if self.tracked.get(key) == Some(&STAGED_VALUE) {
                self.tracked.remove(key);
            }
        }
        self.unflushed -= batch.keys.len();
        batch.objects
    }

    /// Takes the batches the fence has reached (`completed`), their
    /// references into `out` to release outside the lock.
    fn retire(&mut self, completed: u64, out: &mut Vec<O>) {
        while self.inflight.front().is_some_and(|b| b.value <= completed) {
            let Some(done) = self.inflight.pop_front() else {
                break;
            };
            for key in &done.keys {
                if self.tracked.get(key) == Some(&done.value) {
                    self.tracked.remove(key);
                }
            }
            out.extend(done.objects);
        }
    }

    fn lookup(&self, key: usize) -> Option<u64> {
        self.tracked.get(&key).copied()
    }

    /// The value of the oldest batch still in flight, 0 for none.
    fn oldest(&self) -> u64 {
        self.inflight.front().map_or(0, |b| b.value)
    }
}

// VODKA owns one device for the lifetime of the process.
static DEVICE: OnceLock<Option<ID3D12Device3>> = OnceLock::new();
/// The fence every batch signals, at its own value.
static FENCE: OnceLock<Option<ID3D12Fence>> = OnceLock::new();
static PAGING: LazyLock<Mutex<Tracker<Option<ID3D12Pageable>>>> =
    LazyLock::new(|| Mutex::new(Tracker::new()));
/// Serializes a batch's take, `EnqueueMakeResident` and commit, so values
/// reach the paging queue in order, and so a submission behind a flush in
/// progress sees its batch. Never held with [`PAGING`] while blocking.
static FLUSH: Mutex<()> = Mutex::new(());

// Lock-free mirrors of the tracker for [`gate`] and [`settle`], stored
// under the lock by [`publish`] ([`STAGED`] last, loaded first).
/// [`Tracker::unflushed`].
static STAGED: AtomicU64 = AtomicU64::new(0);
/// [`Tracker::oldest`].
static OLDEST: AtomicU64 = AtomicU64::new(0);
/// [`Tracker::latest`].
static LATEST: AtomicU64 = AtomicU64::new(0);
/// Entries in [`Tracker::tracked`].
static TRACKED: AtomicU64 = AtomicU64::new(0);

/// Queues (raw pointers) and the last batch value each was told to wait
/// for. A queue past these slots waits for every newer batch it sees.
const QUEUE_SLOTS: usize = 16;
static QUEUE_KEYS: [AtomicUsize; QUEUE_SLOTS] = [const { AtomicUsize::new(0) }; QUEUE_SLOTS];
static QUEUE_WAITED: [AtomicU64; QUEUE_SLOTS] = [const { AtomicU64::new(0) }; QUEUE_SLOTS];

/// Textures made resident asynchronously, enqueues refused, CPU waits in
/// [`settle`], queue waits put by [`gate`].
static ASYNC_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn paging() -> std::sync::MutexGuard<'static, Tracker<Option<ID3D12Pageable>>> {
    PAGING.lock().unwrap_or_else(|e| e.into_inner())
}

fn publish<O>(p: &Tracker<O>) {
    OLDEST.store(p.oldest(), Ordering::Release);
    LATEST.store(p.latest, Ordering::Release);
    TRACKED.store(p.tracked.len() as u64, Ordering::Release);
    STAGED.store(p.unflushed as u64, Ordering::Release);
}

fn paging_device() -> Option<&'static ID3D12Device3> {
    DEVICE.get().and_then(Option::as_ref)
}

fn fence() -> Option<&'static ID3D12Fence> {
    FENCE.get().and_then(Option::as_ref)
}

/// A resource created with CREATE_NOT_RESIDENT must be enqueued before
/// publication. Older drivers keep the resident creation path.
pub(crate) fn texture_heap_flag(device: &ID3D12Device) -> D3D12_HEAP_FLAGS {
    let paging = DEVICE.get_or_init(|| {
        if !crate::perf_flags::async_resident() {
            return None;
        }
        device
            .cast::<ID3D12Device3>()
            .map_err(|err| {
                tracing::info!(%err, "ID3D12Device3 unavailable, using synchronous texture residency");
            })
            .ok()
    });
    if paging.is_some() {
        D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT
    } else {
        D3D12_HEAP_FLAG_NONE
    }
}

/// Hands `resource`, created not resident ([`texture_heap_flag`]), to the
/// paging queue. `false` where that was refused: the caller lets it go and
/// creates it resident, as before.
pub(crate) fn enqueue(device: &ID3D12Device, resource: &ID3D12Resource) -> bool {
    let Ok(pageable) = resource.cast::<ID3D12Pageable>() else {
        return false;
    };
    let Some(paging_device) = paging_device() else {
        return false;
    };
    let shared = FENCE.get_or_init(|| {
        // SAFETY: a plain creation.
        unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }
            .map_err(|err| {
                tracing::info!(%err, "residency: no paging fence; textures made resident at their creation");
            })
            .ok()
    });
    let Some(fence) = shared.as_ref() else {
        ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        return false;
    };
    // Staged only: the driver is entered at the next flush. The caller has
    // yet to publish the texture, so no list can reference it before that.
    let staged = {
        let mut p = paging();
        let n = p.stage(resource.as_raw() as usize, Some(pageable));
        publish(&p);
        n
    };
    if staged >= BATCH_CAP {
        flush(paging_device, fence);
    }
    true
}

/// Sends the staged textures to the paging queue as one batch. Returns
/// with every texture staged before the call enqueued (or, refused, made
/// resident synchronously), including those of a flush in progress.
fn flush(device: &ID3D12Device3, fence: &ID3D12Fence) {
    let serial = FLUSH.lock().unwrap_or_else(|e| e.into_inner());
    let Some(batch) = paging().take() else {
        return;
    };
    let n = batch.objects.len() as u64;
    // SAFETY: live pageables of the device (the batch holds them) and the
    // fence of ours; the paging queue signals `value` once all are resident.
    let asked = unsafe {
        device.EnqueueMakeResident(
            D3D12_RESIDENCY_FLAG_NONE,
            &batch.objects,
            fence,
            batch.value,
        )
    };
    let released = match asked {
        Ok(()) => {
            let mut p = paging();
            p.commit(batch);
            publish(&p);
            ASYNC_COUNTS[0].fetch_add(n, Ordering::Relaxed);
            Vec::new()
        }
        Err(e) => {
            ASYNC_COUNTS[1].fetch_add(n, Ordering::Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::info!(error = %e, textures = n, "residency: EnqueueMakeResident refused; that batch made resident synchronously (said once)");
            }
            // The textures are already published: make them resident here,
            // before any list that uses them is submitted.
            // SAFETY: live pageables of the device.
            if let Err(e) = unsafe { device.MakeResident(&batch.objects) } {
                static SAID_SYNC: AtomicBool = AtomicBool::new(false);
                if !SAID_SYNC.swap(true, Ordering::Relaxed) {
                    tracing::warn!(error = %e, textures = n, "residency: MakeResident refused too, after a refused enqueue (said once)");
                }
            }
            let mut p = paging();
            let released = p.abandon(batch);
            publish(&p);
            released
        }
    };
    drop(serial);
    drop(released); // COM releases outside both locks.
}

/// Retires the batches the fence has reached, if any.
fn retire(completed: u64) {
    let oldest = OLDEST.load(Ordering::Acquire);
    if oldest == 0 || completed < oldest {
        return;
    }
    let mut released = Vec::new();
    {
        let mut p = paging();
        p.retire(completed, &mut released);
        publish(&p);
    }
    drop(released);
}

/// What a queue must do before a submission.
#[derive(Debug, PartialEq, Eq)]
enum QueueWait {
    None,
    Wait(u64),
}

fn queue_wait(latest: u64, waited: u64, completed: u64) -> QueueWait {
    if latest == 0 || waited >= latest || completed >= latest {
        QueueWait::None
    } else {
        QueueWait::Wait(latest)
    }
}

/// The slot of `key` in `keys`, claiming a free one the first time.
fn slot_in(keys: &[AtomicUsize], key: usize) -> Option<usize> {
    debug_assert_ne!(key, 0);
    for (i, slot) in keys.iter().enumerate() {
        let k = slot.load(Ordering::Acquire);
        if k == key {
            return Some(i);
        }
        if k == 0 {
            match slot.compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(i),
                Err(k) if k == key => return Some(i),
                Err(_) => {}
            }
        }
    }
    None
}

/// Submit a host command list batch behind pending texture paging work.
///
/// # Safety
/// The lists must be closed, valid for this queue, and their resources
/// kept alive until the GPU completes the batch.
pub(crate) unsafe fn execute(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    gate(queue);
    // SAFETY: the caller meets ExecuteCommandLists' requirements.
    unsafe { queue.ExecuteCommandLists(lists) };
}

fn gate(queue: &ID3D12CommandQueue) {
    // Nothing staged and nothing in flight: every batch has completed.
    let staged = STAGED.load(Ordering::Acquire);
    if staged == 0 && OLDEST.load(Ordering::Acquire) == 0 {
        return;
    }
    let (Some(device), Some(fence)) = (paging_device(), fence()) else {
        return;
    };
    if staged != 0 {
        flush(device, fence);
    }
    // SAFETY: a plain query (`u64::MAX` once the device is removed).
    let completed = unsafe { fence.GetCompletedValue() };
    retire(completed);
    let latest = LATEST.load(Ordering::Acquire);
    let slot = slot_in(&QUEUE_KEYS, queue.as_raw() as usize).map(|i| &QUEUE_WAITED[i]);
    let waited = slot.map_or(0, |s| s.load(Ordering::Acquire));
    let QueueWait::Wait(value) = queue_wait(latest, waited, completed) else {
        return;
    };
    // SAFETY: our queue and our fence. Later submissions to this queue
    // stay behind the wait, so it is recorded once it is put.
    match unsafe { queue.Wait(fence, value) } {
        Ok(()) => {
            if let Some(s) = slot {
                s.fetch_max(value, Ordering::AcqRel);
            }
            ASYNC_COUNTS[3].fetch_add(1, Ordering::Relaxed);
        }
        Err(err) => {
            // Never submit a reference to memory that is still being paged in.
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(error = %err, "residency: a queue could not be told to wait for a texture's residency (said once)");
            }
            wait_for(fence, value);
        }
    }
}

/// What a view's writer must do for its texture.
#[derive(Debug, PartialEq, Eq)]
enum Settle {
    /// Not tracked: resident (or never paged by us).
    Resident,
    /// Staged, or in a flush in progress: flush, then look again.
    Flush,
    /// Wait on the CPU for this batch value.
    Wait(u64),
}

fn settle_state(tracked: Option<u64>, completed: u64) -> Settle {
    match tracked {
        None => Settle::Resident,
        Some(STAGED_VALUE) => Settle::Flush,
        Some(v) if completed >= v => Settle::Resident,
        Some(v) => Settle::Wait(v),
    }
}

/// Before a view of `resource` is written where a list already sent may
/// read it: waits (on this thread) until the resource is resident, if its
/// residency is still pending.
pub(crate) fn settle(resource: &ID3D12Resource) {
    if TRACKED.load(Ordering::Acquire) == 0 {
        return;
    }
    let (Some(device), Some(fence)) = (paging_device(), fence()) else {
        return;
    };
    let key = resource.as_raw() as usize;
    let mut released = Vec::new(); // Released outside the paging lock.
    loop {
        // SAFETY: a plain query (`u64::MAX` once the device is removed).
        let completed = unsafe { fence.GetCompletedValue() };
        let tracked = {
            let mut p = paging();
            p.retire(completed, &mut released);
            publish(&p);
            p.lookup(key)
        };
        match settle_state(tracked, completed) {
            Settle::Resident => return,
            // Each flush takes every texture staged before it, this one
            // included (or waits for the flush that took it).
            Settle::Flush => flush(device, fence),
            Settle::Wait(value) => {
                ASYNC_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                let _zone = larp_tracy::zone!("residency: a view waits for its texture");
                wait_for(fence, value);
                return;
            }
        }
    }
}

fn wait_for(fence: &ID3D12Fence, value: u64) {
    // SAFETY: a null event waits synchronously. On failure, poll until
    // completion or device removal (GetCompletedValue returns u64::MAX).
    unsafe {
        if fence
            .SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())
            .is_err()
        {
            while fence.GetCompletedValue() < value {
                std::thread::yield_now();
            }
        }
    }
}

/// For the line of `crate::made`: textures made resident asynchronously,
/// enqueues refused, views that waited, queue waits.
pub(crate) fn async_counts() -> [u64; 4] {
    ASYNC_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_textures_go_out_as_one_batch() {
        let mut t = Tracker::<u32>::new();
        assert_eq!(t.stage(0x10, 1), 1);
        assert_eq!(t.stage(0x20, 2), 2);
        assert_eq!(t.stage(0x30, 3), 3);
        assert_eq!(t.lookup(0x20), Some(STAGED_VALUE));
        assert_eq!(t.unflushed, 3);

        let b = t.take().expect("a batch");
        assert_eq!(b.value, 1);
        assert_eq!(b.keys, [0x10, 0x20, 0x30]);
        assert_eq!(b.objects, [1, 2, 3]);
        assert!(t.staged.is_empty() && t.staged_keys.is_empty());
        // Taken but not committed: still unflushed, still flagged staged.
        assert_eq!(t.unflushed, 3);
        assert_eq!(t.lookup(0x10), Some(STAGED_VALUE));

        t.commit(b);
        assert_eq!(t.unflushed, 0);
        assert_eq!(t.latest, 1);
        assert_eq!(t.oldest(), 1);
        for key in [0x10, 0x20, 0x30] {
            assert_eq!(t.lookup(key), Some(1));
        }
    }

    #[test]
    fn batch_values_grow_by_one_and_empty_takes_burn_none() {
        let mut t = Tracker::<u32>::new();
        assert!(t.take().is_none());
        for (i, key) in [0x10usize, 0x20, 0x30].into_iter().enumerate() {
            t.stage(key, i as u32);
            let b = t.take().expect("a batch");
            assert_eq!(b.value, i as u64 + 1);
            t.commit(b);
            assert_eq!(t.latest, i as u64 + 1);
            assert!(t.take().is_none());
        }
        assert_eq!(t.oldest(), 1);
        assert_eq!(
            t.inflight.iter().map(|b| b.value).collect::<Vec<_>>(),
            [1, 2, 3]
        );
    }

    #[test]
    fn retire_takes_completed_batches_in_order() {
        let mut t = Tracker::<u32>::new();
        t.stage(0x10, 1);
        t.stage(0x20, 2);
        let b = t.take().unwrap();
        t.commit(b);
        t.stage(0x30, 3);
        let b = t.take().unwrap();
        t.commit(b);

        let mut out = Vec::new();
        t.retire(0, &mut out);
        assert!(out.is_empty());
        assert_eq!(t.tracked.len(), 3);

        t.retire(1, &mut out);
        assert_eq!(out, [1, 2]);
        assert_eq!(t.lookup(0x10), None);
        assert_eq!(t.lookup(0x30), Some(2));
        assert_eq!(t.oldest(), 2);

        // A removed device reads u64::MAX: everything retires.
        t.retire(u64::MAX, &mut out);
        assert_eq!(out, [1, 2, 3]);
        assert!(t.tracked.is_empty() && t.inflight.is_empty());
        assert_eq!(t.oldest(), 0);
        assert_eq!(t.latest, 2);
    }

    #[test]
    fn refused_batch_untracks_and_keeps_values_monotonic() {
        let mut t = Tracker::<u32>::new();
        t.stage(0x10, 1);
        t.stage(0x20, 2);
        let refused = t.take().unwrap();
        assert_eq!(refused.value, 1);
        // Staged while the refused batch was in the driver.
        t.stage(0x30, 3);
        assert_eq!(t.unflushed, 3);

        assert_eq!(t.abandon(refused), [1, 2]);
        assert_eq!(t.unflushed, 1);
        assert_eq!(t.lookup(0x10), None);
        assert_eq!(t.lookup(0x30), Some(STAGED_VALUE));
        assert_eq!(t.latest, 0);
        assert_eq!(t.oldest(), 0);

        let b = t.take().unwrap();
        assert_eq!(b.value, 2, "a refused value is never reused");
        t.commit(b);
        assert_eq!(t.latest, 2);
        assert_eq!(t.lookup(0x30), Some(2));
    }

    #[test]
    fn settle_moves_from_staged_to_waiting_to_resident() {
        let mut t = Tracker::<u32>::new();
        assert_eq!(settle_state(t.lookup(0x10), 0), Settle::Resident);
        t.stage(0x10, 1);
        assert_eq!(settle_state(t.lookup(0x10), 0), Settle::Flush);
        let b = t.take().unwrap();
        // A flush in progress still reads as staged: the writer flushes,
        // which waits on FLUSH for it.
        assert_eq!(settle_state(t.lookup(0x10), 0), Settle::Flush);
        t.commit(b);
        assert_eq!(settle_state(t.lookup(0x10), 0), Settle::Wait(1));
        assert_eq!(settle_state(t.lookup(0x10), 1), Settle::Resident);
        let mut out = Vec::new();
        t.retire(1, &mut out);
        assert_eq!(settle_state(t.lookup(0x10), 0), Settle::Resident);
    }

    #[test]
    fn a_queue_waits_once_for_the_latest_batch() {
        // Nothing enqueued yet.
        assert_eq!(queue_wait(0, 0, 0), QueueWait::None);
        // Batch 3 out, the queue never waited: one wait, for 3.
        assert_eq!(queue_wait(3, 0, 0), QueueWait::Wait(3));
        // Already waited for 3, or for a later value.
        assert_eq!(queue_wait(3, 3, 0), QueueWait::None);
        assert_eq!(queue_wait(3, 5, 0), QueueWait::None);
        // Waited for 2 but 3 came since.
        assert_eq!(queue_wait(3, 2, 1), QueueWait::Wait(3));
        // Already paged in: no wait.
        assert_eq!(queue_wait(3, 0, 3), QueueWait::None);
        assert_eq!(queue_wait(3, 0, u64::MAX), QueueWait::None);
    }

    #[test]
    fn queue_slots_are_claimed_once_and_found_again() {
        let keys: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
        assert_eq!(slot_in(&keys, 0xA0), Some(0));
        assert_eq!(slot_in(&keys, 0xB0), Some(1));
        assert_eq!(slot_in(&keys, 0xA0), Some(0));
        assert_eq!(slot_in(&keys, 0xC0), Some(2));
        assert_eq!(
            slot_in(&keys, 0xD0),
            None,
            "full: that queue waits every time"
        );
        assert_eq!(slot_in(&keys, 0xB0), Some(1));
    }
}
