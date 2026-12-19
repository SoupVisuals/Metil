//! Context updates can be coalesced. Disk operations must remain ordered.
use super::{Library, Segment};
use metil::cache::{Cue, analyze_context};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
};

type Catalog = Vec<Arc<Segment>>;
type Results = HashMap<u64, Arc<[Cue]>>;
type Chains = HashMap<Vec<u64>, Vec<Arc<[Cue]>>>;

pub(super) struct Background {
    writable: Arc<AtomicBool>,
    disk: Option<SyncSender<Job>>,
    pub loaded: Receiver<(u64, Option<Segment>)>,
    jobs: triple_buffer::Input<Catalog>,
    results: triple_buffer::Output<Results>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

enum Job {
    Load(u64),
    Save(Arc<Segment>, Vec<u64>),
}

fn refine(catalog: &Catalog, previous: &mut Chains) -> Results {
    let mut updated = Chains::new();
    let mut next = HashMap::new();
    let mut prev = HashMap::new();
    let mut conflicts = HashSet::new();
    let ids: HashSet<_> = catalog.iter().map(|s| s.id).collect();
    for s in catalog {
        for (a, b) in [(s.prev, s.id), (s.id, s.next)] {
            if !ids.contains(&a) || !ids.contains(&b) {
                continue;
            }
            if next.insert(a, b).is_some_and(|id| id != b) {
                conflicts.insert(a);
            }
            if prev.insert(b, a).is_some_and(|id| id != a) {
                conflicts.insert(b);
            }
        }
    }
    next.retain(|a, b| !conflicts.contains(a) && !conflicts.contains(b));
    let mut remaining: HashMap<_, _> = catalog.iter().map(|s| (s.id, s.as_ref())).collect();
    let children: HashSet<_> = next.values().copied().collect();
    let mut out = Results::new();
    for start in catalog.iter().filter(|s| !children.contains(&s.id)) {
        let mut chain = vec![];
        let mut id = start.id;
        while let Some(s) = remaining.remove(&id) {
            chain.push(s);
            let Some(&n) = next.get(&id) else { break };
            id = n;
        }
        // Immutable segment IDs in playback order are a complete dependency
        // list. Extending one song should not reanalyze the whole library.
        let key: Vec<_> = chain.iter().map(|s| s.id).collect();
        let parts = if let Some(parts) = previous.remove(&key) {
            parts
        } else {
            let tracks: Vec<_> = chain.iter().map(|s| &s.track).collect();
            let Ok(cues) = analyze_context(&tracks) else {
                continue;
            };
            let mut cues = cues.into_iter();
            chain
                .iter()
                .map(|s| cues.by_ref().take(s.prints.len()).collect::<Arc<[Cue]>>())
                .collect()
        };
        out.extend(key.iter().copied().zip(parts.iter().cloned()));
        updated.insert(key, parts);
    }
    *previous = updated;
    out
}

impl Background {
    pub fn new(dir: Option<PathBuf>, rate: u32, channels: usize) -> std::io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel(12);
        let writable = Arc::new(AtomicBool::new(dir.is_some()));
        let can_save = writable.clone();
        let disk = dir.as_ref().map(|_| tx);
        let (ready, loaded) = mpsc::channel();
        let (jobs, mut input) = triple_buffer::triple_buffer(&Catalog::new());
        let (mut output, results) = triple_buffer::triple_buffer(&Results::new());
        let stop = Arc::new(AtomicBool::new(false));
        let ending = stop.clone();
        let worker = thread::Builder::new()
            .name("metil-context".into())
            .spawn(move || {
                let mut chains = Chains::new();
                loop {
                    thread::park();
                    let done = ending.load(Ordering::Acquire);
                    if let Some(dir) = &dir {
                        let path = |id: u64| dir.join(format!("{id:020}.bin"));
                        while let Ok(job) = rx.try_recv() {
                            match job {
                                Job::Load(id) => {
                                    if !done {
                                        let _ = ready
                                            .send((id, Segment::load(path(id), rate, channels)));
                                    }
                                }
                                Job::Save(s, expired) if can_save.load(Ordering::Relaxed) => {
                                    match s.save(dir) {
                                        Ok(_) => {
                                            for id in expired {
                                                if let Err(err) = std::fs::remove_file(path(id))
                                                    && err.kind() != std::io::ErrorKind::NotFound
                                                {
                                                    eprintln!(
                                                        "System cache eviction failed: {err}"
                                                    );
                                                    can_save.store(false, Ordering::Relaxed);
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            eprintln!("System cache write failed: {err}");
                                            can_save.store(false, Ordering::Relaxed);
                                        }
                                    }
                                }
                                Job::Save(..) => (),
                            }
                        }
                    }
                    if !done && input.update() {
                        output.write(refine(input.read(), &mut chains));
                    }
                    if done {
                        break;
                    }
                }
            })?;
        Ok(Self {
            writable,
            disk,
            loaded,
            jobs,
            results,
            stop,
            worker: Some(worker),
        })
    }
    pub fn persistent(&self) -> bool {
        self.writable.load(Ordering::Relaxed)
    }
    fn queue(&self, job: Job) -> bool {
        if !self
            .disk
            .as_ref()
            .is_some_and(|tx| tx.try_send(job).is_ok())
        {
            return false;
        }
        self.worker.as_ref().unwrap().thread().unpark();
        true
    }
    pub fn load(&self, id: u64) -> bool {
        self.queue(Job::Load(id))
    }
    pub fn save(&self, s: Arc<Segment>, expired: Vec<u64>) -> bool {
        self.queue(Job::Save(s, expired))
    }
    pub fn submit(&mut self, library: &Library, id: u64) {
        // Refine only the replay and its immediate neighbours. A never
        // repeated stream does not schedule context analysis at all.
        let current = &library.segments[&id];
        let mut catalog = vec![current.clone()];
        for s in library.segments.values() {
            if s.prev == id || s.next == id || current.prev == s.id || current.next == s.id {
                catalog.push(s.clone());
                if catalog.len() == 3 {
                    break;
                }
            }
        }
        self.jobs.write(catalog);
        self.worker.as_ref().unwrap().thread().unpark();
    }
    pub fn get(&mut self, id: u64, block: usize) -> Option<Cue> {
        self.results.read().get(&id)?.get(block).copied()
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}
