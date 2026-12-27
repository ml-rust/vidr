//! The watcher thread that reports the frames of the encode pass.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use vidr::pipeline::PumpControl;

use crate::error::RemasterError;
use crate::run::Progress;

/// How often the watcher reads the pump's counters.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

/// Ends the watcher when it drops, so a panic in the pump ends it too. Otherwise the
/// thread scope waits for the watcher for ever, and the run hangs on the panic.
struct EndWatcher<'a> {
    finished: &'a AtomicBool,
    watcher: Option<&'a Thread>,
}

impl Drop for EndWatcher<'_> {
    fn drop(&mut self) {
        self.finished.store(true, Ordering::Release);
        if let Some(watcher) = self.watcher {
            watcher.unpark();
        }
    }
}

/// Runs `pump` on this thread while a watcher thread reports the frames it
/// encodes. A run with no watcher thread still completes, with no frame events.
pub(super) fn watch_frames<P, T, E>(
    progress: &mut P,
    control: &PumpControl,
    total: u64,
    pump: impl FnOnce() -> Result<T, E>,
) -> Result<T, RemasterError>
where
    P: FnMut(Progress) + Send,
    RemasterError: From<E>,
{
    let finished = AtomicBool::new(false);
    let started = Instant::now();
    let result = thread::scope(|scope| {
        let watcher = thread::Builder::new()
            .name("vidr-progress".to_owned())
            .spawn_scoped(scope, || {
                let mut shown = 0;
                loop {
                    let done = finished.load(Ordering::Acquire);
                    let count = control.progress().frames_out;
                    if count != shown {
                        shown = count;
                        progress(Progress::Frames {
                            count,
                            total,
                            elapsed: started.elapsed(),
                        });
                    }
                    if done {
                        return;
                    }
                    thread::park_timeout(PROGRESS_INTERVAL);
                }
            })
            .ok();
        let end = EndWatcher {
            finished: &finished,
            watcher: watcher.as_ref().map(|watcher| watcher.thread()),
        };
        let result = pump();
        drop(end);
        if let Some(watcher) = watcher {
            // A panic in the caller's callback does not change the run's result.
            let _ = watcher.join();
        }
        result
    });
    Ok(result?)
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::mpsc;

    use super::*;

    #[test]
    fn a_panic_in_the_pump_reaches_the_caller() {
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let caught = catch_unwind(AssertUnwindSafe(|| {
                watch_frames(
                    &mut |_| {},
                    &PumpControl::new(),
                    1,
                    || -> Result<(), RemasterError> { panic!("the pump fails") },
                )
            }));
            // The receiver is gone only when the test has already failed.
            let _ = sender.send(caught.is_err());
        });
        let panicked = receiver.recv_timeout(Duration::from_secs(10));
        assert_eq!(panicked, Ok(true), "the watcher thread kept the run open");
    }
}
