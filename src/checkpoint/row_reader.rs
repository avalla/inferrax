//! Parallel page-in for sparse embedding rows. Touching 48 scattered rows of a
//! mapped n-gram table costs one serial disk fault each. Reading the same ranges
//! first from several threads fills the page cache, so the ordinary mmap lookup
//! that follows finds every page resident. Never a source of tensor data: a
//! failed or short read only leaves the original fault path in charge.
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

const WORKERS: usize = 16;
type Job = (usize, Range<usize>);

pub(super) struct RowReader {
    jobs: Option<mpsc::Sender<Job>>,
    done: mpsc::Receiver<()>,
    workers: Vec<JoinHandle<()>>,
}

impl RowReader {
    pub(super) fn new(files: Vec<File>) -> Self {
        let (jobs, queue) = mpsc::channel::<Job>();
        let (finished, done) = mpsc::channel();
        let (files, queue) = (Arc::new(files), Arc::new(Mutex::new(queue)));
        let workers = (0..WORKERS).filter_map(|i| {
            let (files, queue, finished) = (files.clone(), queue.clone(), finished.clone());
            thread::Builder::new().name(format!("row-reader-{i}")).spawn(move || {
                let mut buf = Vec::new();
                loop {
                    let job = match queue.lock() { Ok(rx) => rx.recv(), Err(_) => break };
                    let Ok((file, range)) = job else { break };
                    buf.resize(range.len(), 0);
                    let _ = files[file].read_exact_at(&mut buf, range.start as u64);
                    if finished.send(()).is_err() { break; }
                }
            }).ok()
        }).collect();
        Self { jobs: Some(jobs), done, workers }
    }

    /// Returns after every range was attempted.
    pub(super) fn load(&self, ranges: impl Iterator<Item = Job>) {
        let Some(jobs) = &self.jobs else { return };
        let sent = ranges.take_while(|job| jobs.send(job.clone()).is_ok()).count();
        // Without any live worker the channel is closed and recv fails at once.
        for _ in 0..sent { if self.done.recv().is_err() { break; } }
    }
}

impl Drop for RowReader {
    fn drop(&mut self) {
        self.jobs.take();
        for worker in self.workers.drain(..) { let _ = worker.join(); }
    }
}
