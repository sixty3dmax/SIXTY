//! Opt-in host *elapsed* time from one returning title Present to the next.
//! Not GPU timestamps, scheduled CPU time, a causal critical path, or guest simulation time.
//! Events are serialized at the sampling instant, not drained later by frame ID. An active
//! scope crossing the boundary is split there. Recording a nested scope replaces the outer
//! phase on that thread until it ends. Other threads are separate and may overlap.
//! See `CPU_BREAKDOWN.md` beside the run kit for coverage/limitations.
use std::{
    cell::Cell,
    marker::PhantomData,
    rc::Rc,
    sync::{Mutex, OnceLock},
    thread::ThreadId,
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Phase {
    PresentOther,
    DxgiPresent,
    PacingWait,
    TitleExecuteOther,
    SubmitOther,
    ThinWait,
    ThinTranslate,
    EclDriver,
    ShadowWatch,
    CardFenceWait,
    RelayWait,
    SubmitLock,
    PsoSlowCreateOrWait,
    ReportOutput,
    TitleFenceWait,
    DstorageStall,
}
use Phase::*;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
const N: usize = DstorageStall as usize + 1;
const NAMES: [&str; N] = [
    "present_other",
    "dxgi_present",
    "pacing_wait",
    "title_ecl_other",
    "host_submit_other",
    "thin_condvar",
    "thin_translate",
    "ecl_driver_lists",
    "shadow_writewatch",
    "host_card_fence",
    "relay_wait",
    "submission_lock",
    "pso_slow_create_or_wait",
    "diagnostic_report_output",
    "title_fence_wait",
    "dstorage_title_stall",
];
const MAX_LANES: usize = 96;
const DEPTH: usize = 16;
const OVERFLOW: u64 = u64::MAX;
const PERIOD: u64 = 5_000_000_000;
type Times = [u64; N];
type Sample = (u64, Phase);

#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("LARP_CPU_BREAKDOWN").as_deref(), Ok("1")))
}

struct Lane<K> {
    id: K,
    stack: [Sample; DEPTH],
    depth: usize,
    last: u64,
    exclusive: Times,
    present_inclusive: u64,
}
impl<K> Lane<K> {
    fn new(id: K, now: u64) -> Self {
        Self {
            id,
            stack: [(0, PresentOther); DEPTH],
            depth: 0,
            last: now,
            exclusive: [0; N],
            present_inclusive: 0,
        }
    }
    fn charge(&mut self, now: u64) {
        let delta = now.saturating_sub(self.last);
        if let Some((_, phase)) = self.stack[..self.depth].last() {
            let v = &mut self.exclusive[*phase as usize];
            *v = v.saturating_add(delta);
            if self.stack[..self.depth].iter().any(|e| e.1 == PresentOther) {
                self.present_inclusive = self.present_inclusive.saturating_add(delta);
            }
        }
        self.last = now;
    }
}
#[derive(Clone, Default)]
struct Interval {
    id: u64,
    ns: u64,
    wall: Times,   // exclusive wall on the returning present thread
    others: Times, // sum of exclusive elapsed spans on all OTHER threads
    api: u64,      // present call inclusive, overlaps wall; do not add
    unknown: u64,
}
#[derive(Default)]
struct Window {
    count: u64,
    ns: u64,
    wall: Times,
    others: Times,
    api: u64,
    unknown: u64,
    max: Interval,
    first_id: u64,
    last_id: u64,
    incomplete_frames: u64,
    drops: u64,
    switches: u64,
    first_ecl_count: u64,
    first_ecl_ns: u64,
}
fn merge(a: &mut Times, b: &Times) {
    for (v, w) in a.iter_mut().zip(b) {
        *v = v.saturating_add(*w);
    }
}
struct Timeline<K> {
    lanes: Vec<Lane<K>>,
    token: u64,
    overflow_live: usize,
    incomplete: bool,
    last: Option<(K, u64)>,
    first_ecl: Option<u64>,
    win: Window,
}
impl<K: Eq + Copy> Default for Timeline<K> {
    fn default() -> Self {
        Self {
            lanes: Vec::new(),
            token: 0,
            overflow_live: 0,
            incomplete: false,
            last: None,
            first_ecl: None,
            win: Window::default(),
        }
    }
}
impl<K: Eq + Copy> Timeline<K> {
    fn enter(&mut self, tid: K, phase: Phase, now: u64) -> u64 {
        if phase == TitleExecuteOther && self.last.is_some() && self.first_ecl.is_none() {
            self.first_ecl = Some(now);
        }
        let i = if let Some(i) = self.lanes.iter().position(|l| l.id == tid) {
            i
        } else {
            if self.lanes.len() == MAX_LANES {
                return self.overflow();
            }
            self.lanes.push(Lane::new(tid, now));
            self.lanes.len() - 1
        };
        let l = &mut self.lanes[i];
        if l.depth == DEPTH {
            return self.overflow();
        }
        l.charge(now);
        self.token = if self.token >= OVERFLOW - 1 {
            1
        } else {
            self.token + 1
        };
        l.stack[l.depth] = (self.token, phase);
        l.depth += 1;
        self.token
    }
    fn overflow(&mut self) -> u64 {
        self.win.drops += 1;
        self.overflow_live += 1;
        self.incomplete = true;
        OVERFLOW
    }
    fn leave(&mut self, tid: K, token: u64, now: u64) {
        if token == OVERFLOW {
            self.overflow_live = self.overflow_live.saturating_sub(1);
            return;
        }
        if token == 0 {
            return;
        }
        if let Some(l) = self.lanes.iter_mut().find(|l| l.id == tid)
            && let Some(i) = l.stack[..l.depth].iter().position(|e| e.0 == token)
        {
            l.charge(now);
            l.stack.copy_within(i + 1..l.depth, i);
            l.depth -= 1;
        }
    }
    fn boundary(&mut self, id: u64, tid: K, now: u64, period: u64) -> Option<Window> {
        let previous = self.last.replace((tid, now));
        let mut frame = Interval {
            id,
            ..Default::default()
        };
        for l in &mut self.lanes {
            l.charge(now);
            if l.id == tid {
                frame.wall = l.exclusive;
                frame.api = l.present_inclusive;
            } else {
                merge(&mut frame.others, &l.exclusive);
            }
            l.exclusive = [0; N];
            l.present_inclusive = 0;
        }
        self.lanes.retain(|l| l.depth != 0);
        let first_ecl = self.first_ecl.take();
        let incomplete = std::mem::replace(&mut self.incomplete, self.overflow_live != 0);
        let Some((prior_tid, prior)) = previous else {
            self.win = Window::default();
            return None;
        };
        frame.ns = now.saturating_sub(prior);
        frame.unknown = frame.ns.saturating_sub(frame.wall.iter().sum::<u64>());
        let win = &mut self.win;
        if let Some(t) = first_ecl {
            win.first_ecl_count += 1;
            win.first_ecl_ns += t.saturating_sub(prior);
        }
        win.switches += u64::from(tid != prior_tid);
        merge(&mut win.wall, &frame.wall);
        merge(&mut win.others, &frame.others);
        win.ns += frame.ns;
        win.unknown += frame.unknown;
        win.api += frame.api;
        if win.count == 0 {
            win.first_id = frame.id;
        }
        win.last_id = frame.id;
        win.incomplete_frames += u64::from(incomplete);
        win.count += 1;
        if win.count == 1 || frame.ns > win.max.ns {
            win.max = frame;
        }
        (win.ns >= period).then(|| std::mem::take(win))
    }
}
struct Recorder {
    epoch: Instant,
    timeline: Timeline<ThreadId>,
}
fn update<R>(f: impl FnOnce(&mut Timeline<ThreadId>, ThreadId, u64) -> R) -> R {
    static REC: OnceLock<Mutex<Recorder>> = OnceLock::new();
    let rec = REC.get_or_init(|| {
        Mutex::new(Recorder {
            epoch: Instant::now(),
            timeline: Timeline::default(),
        })
    });
    let tid = std::thread::current().id();
    let mut g = rec.lock().unwrap_or_else(|p| p.into_inner());
    let now = g.epoch.elapsed().as_nanos() as u64;
    f(&mut g.timeline, tid, now)
}
/// A guard belongs to the calling thread and neither crosses await/thread boundaries nor owns a lock.
#[must_use = "hold the span guard for the measured operation"]
pub struct Scope {
    token: u64,
    _thread: PhantomData<Rc<()>>,
}
#[inline]
fn gated<T: Default>(on: bool, f: impl FnOnce() -> T) -> T {
    if on { f() } else { T::default() }
}
#[inline]
pub fn scope(phase: Phase) -> Scope {
    // In the off case no TLS, clocks, lock, allocations, or ID lookup.
    let token = gated(enabled(), || update(|t, id, n| t.enter(id, phase, n)));
    Scope {
        token,
        _thread: PhantomData,
    }
}
impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        if self.token != 0 {
            update(|t, id, n| t.leave(id, self.token, n));
        }
    }
}
impl Scope {
    /// Called once after all title-Present work. Rendering/log I/O is deliberately outside the trace lock.
    pub(crate) fn presented(mut self, frame: u64) {
        if !enabled() {
            return;
        }
        let token = std::mem::take(&mut self.token);
        let window = update(|t, id, n| {
            t.leave(id, token, n);
            let first = t.last.is_none();
            let report = t.boundary(frame, id, n, PERIOD);
            if first {
                let _ = take_samples();
                let _ = crate::descriptor::host::kept_probe::take();
            }
            report.map(|w| (w, take_samples(), crate::descriptor::host::kept_probe::take()))
        });
        if let Some((w, sampled, kept)) = window {
            // This runs after one boundary; account the log formatting/I/O in the next interval.
            let _report = scope(ReportOutput);
            let [attempts, hits, busy, elapsed, max] = kept;
            tracing::info!(target: "cpu_breakdown", last_returned_frame=w.last_id,
                title_view_kept_fallback_attempts=attempts, sampled_hits=hits, sampled_contended=busy,
                sampled_acquire_elapsed_ms=ms(elapsed), max_sampled_acquire_ms=ms(max),
                "1/64 per thread, title view resource publication only, excluding bypass and dynamic slots; sampled acquisition latency, not frame wall");
            print_window(w, sampled);
        }
    }
}
fn ms(ns: u64) -> f64 {
    ns as f64 * 1.0e-6
}
fn fields(v: &Times, count: u64) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for (&name, &ns) in NAMES.iter().zip(v) {
        let _ = write!(out, " {name}={:.3}", ms(ns) / count as f64);
    }
    out
}
fn print_window(w: Window, sampled: [SampleTotals; 2]) {
    let avg = |ns| ms(ns) / w.count as f64;
    let worst = &w.max;
    let (i, &big) = worst
        .wall
        .iter()
        .enumerate()
        .max_by_key(|(_, n)| **n)
        .unwrap();
    let largest = if worst.unknown >= big {
        "unattributed"
    } else {
        NAMES[i]
    };
    let [decode, tables] = sampled;
    tracing::info!(target: "cpu_breakdown", frames=w.count, first_returned_frame=w.first_id, last_returned_frame=w.last_id, wall_ms_per_frame=avg(w.ns),
        present_api_inclusive_ms_per_frame=avg(w.api), unknown_wall_ms_per_frame=avg(w.unknown),
        returning_thread_exclusive_ms=%fields(&w.wall,w.count), other_threads_sum_ms_per_frame=%fields(&w.others,w.count),
        max_returned_title_frame=worst.id, max_wall_ms=ms(worst.ns),
        max_unknown_wall_ms=ms(worst.unknown), max_present_api_inclusive_ms=ms(worst.api),
        max_frame_returning_thread_ms=%fields(&worst.wall,1), max_frame_other_threads_sum_ms=%fields(&worst.others,1),
        largest_returning_thread_wall_bucket=largest, interval_to_first_new_title_ecl_observations=w.first_ecl_count,
        return_to_first_new_title_ecl_avg_ms=ms(w.first_ecl_ns)/w.first_ecl_count.max(1) as f64,
        present_thread_switches=w.switches, truncated_scopes=w.drops, incomplete_frames=w.incomplete_frames,
        descriptor_sample_stride_per_thread=64, descriptor_table_calls=tables.calls, descriptor_table_samples=tables.count,
        descriptor_table_sampled_ms=ms(tables.ns), descriptor_table_max_sample_ms=ms(tables.max_ns),
        layout_decode_calls=decode.calls, layout_decode_samples=decode.count, layout_decode_sampled_ms=ms(decode.ns), layout_decode_max_sample_ms=ms(decode.max_ns),
        "host wall between title Present returns; inclusive/samples/other threads are NOT additive wall; guest sim / GPU execution not observable");
}
// One real sample per 64 entries of *each* call site on each thread. Only sampled
// completions lock their separate counter (never the timeline); no clocks, locks,
// atomics or TLS in the disabled path after the immutable config check. Decode is
// inside stage_lists, so the two samples must not be added, or added to frame wall.
#[derive(Clone, Copy, Default)]
struct SampleTotals {
    calls: u64,
    count: u64,
    ns: u64,
    max_ns: u64,
}
impl SampleTotals {
    fn add(&mut self, ns: u64) {
        self.count += 1;
        self.ns = self.ns.saturating_add(ns);
        self.max_ns = self.max_ns.max(ns);
    }
}
static SAMPLES: Mutex<[SampleTotals; 2]> = Mutex::new(
    [SampleTotals {
        calls: 0,
        count: 0,
        ns: 0,
        max_ns: 0,
    }; 2],
);
// Single-writer cacheline per visiting thread: every eligible call increments one
// counter without locked RMW. Capacity is fixed; later threads share only overflow.
// A once-per-window reader samples monotonic totals (no assumption of serial draws).
#[repr(align(64))]
struct Visits([AtomicU64; 2]);
static VISITS: [Visits; MAX_LANES] =
    [const { Visits([const { AtomicU64::new(0) }; 2]) }; MAX_LANES];
static OVERFLOW_VISITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static NEXT_VISITOR: AtomicUsize = AtomicUsize::new(0);
thread_local! {static VISITOR:usize=NEXT_VISITOR.fetch_add(1,Relaxed);}
fn visit(site: usize) -> bool {
    VISITOR.with(|id| {
        if let Some(slot) = VISITS.get(*id) {
            let v = &slot.0[site];
            let n = v.load(Relaxed).wrapping_add(1);
            v.store(n, Relaxed);
            n & 63 == 0
        } else {
            OVERFLOW_VISITS[site].fetch_add(1, Relaxed);
            TICK.with(|t| next_sample(t, site))
        }
    })
}
fn take_samples() -> [SampleTotals; 2] {
    static LAST: Mutex<[u64; 2]> = Mutex::new([0; 2]);
    let mut previous = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let mut v = std::mem::take(&mut *SAMPLES.lock().unwrap_or_else(|e| e.into_inner()));
    for site in 0..2 {
        let calls = VISITS
            .iter()
            .fold(OVERFLOW_VISITS[site].load(Relaxed), |count, l| {
                count.wrapping_add(l.0[site].load(Relaxed))
            });
        v[site].calls = calls.wrapping_sub(previous[site]);
        previous[site] = calls;
    }
    v
}
thread_local! { static TICK: Cell<[u8;2]> = const { Cell::new([0;2]) }; }
fn next_sample(c: &Cell<[u8; 2]>, site: usize) -> bool {
    let mut ticks = c.get();
    ticks[site] = (ticks[site] + 1) & 63;
    c.set(ticks);
    ticks[site] == 0
}
#[must_use]
pub(crate) struct LayoutSample(Option<(usize, Instant)>);
#[inline]
fn descriptor_sample(site: usize) -> LayoutSample {
    LayoutSample(gated(enabled(), || {
        visit(site).then(|| (site, Instant::now()))
    }))
}
#[inline]
pub(crate) fn layout_sample() -> LayoutSample {
    descriptor_sample(0)
}
#[inline]
pub(crate) fn stage_lists_sample() -> LayoutSample {
    descriptor_sample(1)
}
impl Drop for LayoutSample {
    #[inline]
    fn drop(&mut self) {
        if let Some((site, start)) = self.0 {
            // Read the timer before contending on the sample counter. Completions
            // are assigned to the report window in which they were published.
            let ns = start.elapsed().as_nanos() as u64;
            SAMPLES.lock().unwrap_or_else(|e| e.into_inner())[site].add(ns);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlapping_workers_nested_phases_and_spike_are_not_summed_into_wall() {
        let mut t = Timeline::default();
        assert!(t.boundary(1, 1, 100, 100).is_none());
        let p = t.enter(1, PresentOther, 110);
        let w = t.enter(2, ThinTranslate, 112);
        let e = t.enter(1, EclDriver, 117);
        t.leave(1, e, 122);
        t.leave(1, p, 130);
        assert!(t.boundary(2, 1, 160, 100).is_none());
        t.leave(2, w, 180);
        let x = t.enter(1, TitleExecuteOther, 185);
        t.leave(1, x, 199);
        let r = t.boundary(3, 1, 205, 100).unwrap();
        assert_eq!(r.count, 2);
        assert_eq!(r.ns, 105);
        assert_eq!(r.wall[PresentOther as usize], 15);
        assert_eq!(r.wall[EclDriver as usize], 5);
        assert_eq!(r.wall[TitleExecuteOther as usize], 14);
        assert_eq!(r.unknown, 71);
        assert_eq!(r.api, 20);
        assert_eq!(r.others[ThinTranslate as usize], 68);
        assert_eq!(
            (r.max.id, r.max.ns, r.max.others[ThinTranslate as usize]),
            (2, 60, 48)
        );
        assert_eq!((r.first_ecl_ns, r.first_ecl_count), (25, 1));
    }
    #[test]
    fn active_scopes_survive_reset_and_owner_switch_without_back_charge() {
        let mut t = Timeline::default();
        let a = t.enter(1, SubmitOther, 0);
        assert!(t.boundary(5, 1, 4, 10).is_none());
        let b = t.enter(1, SubmitLock, 5);
        let r = t.boundary(6, 2, 14, 10).unwrap();
        assert_eq!(r.switches, 1);
        assert_eq!(r.unknown, 10);
        assert_eq!(r.others[SubmitOther as usize], 1);
        assert_eq!(r.others[SubmitLock as usize], 9);
        t.leave(1, a, 16);
        t.leave(1, b, 19);
        let r = t.boundary(7, 1, 24, 10).unwrap();
        assert_eq!(r.wall[SubmitLock as usize], 5);
        assert_eq!(r.wall[SubmitOther as usize], 0);
        assert_eq!(r.unknown, 5);
    }
    #[test]
    fn off_skips_the_clock_tls_and_collector_closures() {
        assert_eq!(
            gated(false, || -> u64 { panic!("must not enter the collector") }),
            0
        );
        assert!(gated(false, || -> Option<Instant> { panic!("must not sample") }).is_none());
        drop(Scope {
            token: 0,
            _thread: PhantomData,
        });
        drop(LayoutSample(None));
        assert_eq!(gated(true, || 7_u64), 7);
    }
    #[test]
    fn sampled_sites_are_independent_and_report_actual_values_not_estimates() {
        let _ = take_samples();
        let seen = std::thread::spawn(|| (0..130).filter(|_| visit(1)).count())
            .join()
            .unwrap();
        assert_eq!(seen, 2);
        assert_eq!(take_samples()[1].calls, 130);
        assert_eq!(take_samples()[1].calls, 0);
        let c = Cell::new([0; 2]);
        for i in 1..=128 {
            assert_eq!(next_sample(&c, 0), i % 64 == 0);
            if i % 2 == 0 {
                assert_eq!(next_sample(&c, 1), i == 128);
            }
        }
        let mut s = SampleTotals::default();
        s.add(3);
        s.add(9);
        assert_eq!((s.count, s.ns, s.max_ns), (2, 12, 9));
    }
    #[test]
    fn capacity_is_bounded_and_overflow_is_reported() {
        let mut t = Timeline::default();
        t.boundary(1, 0, 0, 30);
        for i in 0..MAX_LANES {
            assert_ne!(t.enter(i, SubmitOther, 1), 0);
        }
        assert_eq!(t.enter(MAX_LANES, SubmitOther, 1), OVERFLOW);
        for _ in 1..DEPTH {
            assert_ne!(t.enter(0, SubmitOther, 2), 0);
        }
        assert_eq!(t.enter(0, EclDriver, 3), OVERFLOW);
        assert_eq!(t.boundary(2, 0, 30, 30).unwrap().drops, 2);
        assert_eq!(t.lanes.len(), MAX_LANES);
        assert_eq!(t.boundary(3, 0, 60, 30).unwrap().incomplete_frames, 1);
        t.leave(MAX_LANES, OVERFLOW, 61);
        t.leave(0, OVERFLOW, 62);
        assert_eq!(t.boundary(4, 0, 90, 30).unwrap().incomplete_frames, 1);
        assert_eq!(t.boundary(5, 0, 120, 30).unwrap().incomplete_frames, 0);
    }
}
