//! Single background consumer. Superseded catalogs can be skipped because
//! every update describes the entire current bounded set of immutable segments.
use super::{Library, Segment};
use metil::cache::{Cue, analyze_context};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

type Catalog = Vec<Arc<Segment>>;
type Results = HashMap<u64, Arc<[Cue]>>;
type Chains = HashMap<Vec<u64>, Vec<Arc<[Cue]>>>;

pub(super) struct Background {
    jobs: triple_buffer::Input<Catalog>,
    results: triple_buffer::Output<Results>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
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
    pub fn new(dir: Option<PathBuf>, library: &Library) -> std::io::Result<Self> {
        let (jobs, mut input) = triple_buffer::triple_buffer(&Catalog::new());
        let (mut output, results) = triple_buffer::triple_buffer(&Results::new());
        let stop = Arc::new(AtomicBool::new(false));
        let ending = stop.clone();
        let worker = thread::Builder::new()
            .name("metil-context".into())
            .spawn(move || {
                let mut files = HashMap::new();
                let mut writable = true;
                let mut chains = Chains::new();
                loop {
                    thread::park();
                    let done = ending.load(Ordering::Acquire);
                    if input.update() {
                        let catalog = input.read();
                        if let Some(dir) = &dir {
                            let ids: HashSet<_> = catalog.iter().map(|s| s.id).collect();
                            files.retain(|id, path| {
                                if ids.contains(id) {
                                    return true;
                                }
                                let _ = std::fs::remove_file(path);
                                false
                            });
                            for s in catalog.iter() {
                                if files.contains_key(&s.id) {
                                    continue;
                                }
                                if let Some(path) = &s.path {
                                    files.insert(s.id, path.clone());
                                } else if writable {
                                    match s.save(dir) {
                                        Ok(path) => {
                                            files.insert(s.id, path);
                                        }
                                        Err(err) => {
                                            writable = false;
                                            eprintln!(
                                                "System cache switched to memory only: {err}"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if !done {
                            output.write(refine(catalog, &mut chains));
                        }
                    }
                    if done {
                        break;
                    }
                }
            })?;
        let mut bg = Self {
            jobs,
            results,
            stop,
            worker: Some(worker),
        };
        bg.submit(library);
        Ok(bg)
    }
    pub fn submit(&mut self, library: &Library) {
        self.jobs.write(
            library
                .order
                .iter()
                .map(|id| library.segments[id].clone())
                .collect(),
        );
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
