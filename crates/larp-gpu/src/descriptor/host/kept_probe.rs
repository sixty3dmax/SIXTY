//! Sample actual per-slot resource locks on the title view publication fallback.
//! The release made_ready bypass, dynamic slots and sampler slots do not visit here.

use std::{
    cell::Cell,
    sync::{
        Mutex, MutexGuard, TryLockError,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

#[repr(align(64))]
struct Lane(AtomicU64);
static COUNTS: [Lane; 64] = [const { Lane(AtomicU64::new(0)) }; 64];
static OVERFLOW: AtomicU64 = AtomicU64::new(0);
static NEXT: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static ID: usize = NEXT.fetch_add(1, Relaxed);
    static OVERFLOW_TICK: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn sampled(n: u64) -> bool {
    n & 63 == 0
}

pub(super) fn visit() -> bool {
    ID.with(|id| {
        if let Some(slot) = COUNTS.get(*id) {
            // Only this thread writes this cache line. The reporter only loads it.
            let n = slot.0.load(Relaxed).wrapping_add(1);
            slot.0.store(n, Relaxed);
            sampled(n)
        } else {
            OVERFLOW.fetch_add(1, Relaxed);
            OVERFLOW_TICK.with(|tick| {
                let n = tick.get().wrapping_add(1);
                tick.set(n);
                sampled(n)
            })
        }
    })
}

fn acquire<T>(slot: &Mutex<T>, on_busy: impl FnOnce()) -> (MutexGuard<'_, T>, bool) {
    match slot.try_lock() {
        Ok(g) => (g, false),
        Err(TryLockError::Poisoned(e)) => (e.into_inner(), false),
        Err(TryLockError::WouldBlock) => {
            on_busy();
            (slot.lock().unwrap_or_else(|e| e.into_inner()), true)
        }
    }
}

// The reporter never takes a descriptor/made lock. Writers release the slot before
// taking this dedicated counter lock, and only once per 64 eligible visits.
#[derive(Default)]
struct Totals {
    last_calls: u64,
    hit: u64,
    busy: u64,
    ns: u64,
    max: u64,
}
static TOTAL: Mutex<Totals> = Mutex::new(Totals { last_calls: 0, hit: 0, busy: 0, ns: 0, max: 0 });

pub(super) fn replace_sampled<T>(slot: &Mutex<Option<T>>, value: Option<T>) -> Option<T> {
    let t = Instant::now();
    let (mut g, busy) = acquire(slot, || {});
    let ns = t.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
    let old = std::mem::replace(&mut *g, value);
    drop(g);
    let mut s = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    s.hit += u64::from(!busy);
    s.busy += u64::from(busy);
    s.ns = s.ns.saturating_add(ns);
    s.max = s.max.max(ns);
    old
}

/// Attempts are observed on entry, sampled acquisitions on completion. Calls
/// crossing a report boundary can land in different windows for those two counts.
pub(crate) fn take() -> [u64; 5] {
    let calls = COUNTS.iter().fold(OVERFLOW.load(Relaxed), |n, l| n.wrapping_add(l.0.load(Relaxed)));
    let mut g = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    let old = std::mem::replace(&mut *g, Totals { last_calls: calls, ..Totals::default() });
    [calls.wrapping_sub(old.last_calls), old.hit, old.busy, old.ns, old.max]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_stride_and_idle_replace_preserve_identity_and_drop_order() {
        for n in 1..=128 { assert_eq!(sampled(n), n == 64 || n == 128); }
        let value = Mutex::new(Some(7));
        assert_eq!(replace_sampled(&value, Some(11)), Some(7));
        assert_eq!(replace_sampled(&value, None), Some(11));
        assert!(value.lock().unwrap().is_none());
    }

    #[test]
    fn busy_acquisition_is_not_reported_as_a_hit_and_poison_keeps_the_value() {
        let value = Mutex::new(Some(7));
        let held = value.lock().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|threads| {
            let waiter = threads.spawn(|| {
                let (g, busy) = acquire(&value, || tx.send(()).unwrap());
                assert!(busy);
                assert_eq!(*g, Some(7));
            });
            rx.recv().unwrap();
            drop(held);
            waiter.join().unwrap();
        });
        let _ = std::panic::catch_unwind(|| {
            let _held = value.lock().unwrap();
            panic!("poison for test");
        });
        let (g, busy) = acquire(&value, || panic!("poisoned unlocked mutex should be obtainable"));
        assert!(!busy);
        assert_eq!(*g, Some(7));
    }
}
