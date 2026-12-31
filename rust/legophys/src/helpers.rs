//! A few threads that wait between ticks, for work that is over in a fraction of a millisecond: starting threads anew
//! would take as long, and they would come without what each thread remembers about shapes.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

type Work = &'static (dyn Fn(usize) + Sync);

#[derive(Default)]
struct State {
    round: u64,
    /// The work of this round while there may be some left, and for how many helpers.
    work: Option<(Work, usize)>,
    /// Helpers still at work on this round.
    busy: usize,
    failed: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
}

struct Pool {
    process: u32,
    helpers: usize,
    shared: Arc<Shared>,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

fn helper(shared: &Shared, me: usize, mut seen: u64) {
    loop {
        let work = {
            let mut s = shared.state.lock().unwrap();
            while s.round == seen {
                s = shared.start.wait(s).unwrap();
            }
            seen = s.round;
            // Whoever wakes up when the others are done already is not waited for.
            let Some((work, _)) = s.work.filter(|w| me < w.1) else { continue };
            s.busy += 1;
            work
        };
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(me + 1))).is_ok();
        let mut s = shared.state.lock().unwrap();
        s.failed |= !ok;
        s.busy -= 1;
        if s.busy == 0 {
            shared.done.notify_one();
        }
    }
}

/// Calls `job` once for each number below `count`, on up to `threads` threads (this one included), in no fixed order.
/// `begin` is called first on each of them. Another world that is at it in this process at the same time: on this one only.
pub(crate) fn each(threads: usize, count: usize, begin: impl Fn() + Sync, job: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    let work = |_: usize| {
        begin();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            job(i);
        }
    };
    let helpers = threads.min(count).saturating_sub(1);
    let Some(mut pool) = (helpers > 0).then(|| POOL.try_lock().ok()).flatten() else { return work(0) };
    // The threads of a process do not live on in a fork of it.
    if pool.as_ref().is_none_or(|p| p.process != std::process::id()) {
        *pool = Some(Pool { process: std::process::id(), helpers: 0, shared: Arc::default() });
    }
    let pool = pool.as_mut().unwrap();
    while pool.helpers < helpers {
        let (shared, me) = (pool.shared.clone(), pool.helpers);
        // A new thread has seen all rounds so far, and there is none under way.
        let seen = shared.state.lock().unwrap().round;
        if std::thread::Builder::new().name("legophys".into()).spawn(move || helper(&shared, me, seen)).is_err() {
            break;
        }
        pool.helpers += 1;
    }
    let helpers = helpers.min(pool.helpers);
    let work: &(dyn Fn(usize) + Sync) = &work;
    // SAFETY: a helper takes it only while `work` is set, counting itself into `busy` under the same lock; this function takes
    // it away and waits until `busy` is 0 before it returns or unwinds.
    let lasting: Work = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Work>(work) };
    {
        let mut s = pool.shared.state.lock().unwrap();
        s.round += 1;
        s.work = Some((lasting, helpers));
        s.busy = 0;
        s.failed = false;
    }
    pool.shared.start.notify_all();
    let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(0)));
    let mut s = pool.shared.state.lock().unwrap();
    s.work = None;
    while s.busy > 0 {
        s = pool.shared.done.wait(s).unwrap();
    }
    let failed = s.failed;
    drop(s);
    if let Err(e) = mine {
        std::panic::resume_unwind(e);
    }
    assert!(!failed, "a helper thread failed");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_job_is_done_once_whatever_the_number_of_threads() {
        for threads in [1, 2, 4, 3, 6, 1, 4] {
            for count in [0, 1, 2, 7, 1000] {
                let seen: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
                each(threads, count, || (), |i| { seen[i].fetch_add(1, Ordering::Relaxed); });
                assert!(seen.iter().all(|s| s.load(Ordering::Relaxed) == 1), "{threads} threads, {count} jobs");
            }
        }
    }
}
