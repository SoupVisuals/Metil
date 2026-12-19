//! Two independent budgets. Only a confirmed replay can consume disk space.
use super::{HOP, MAX_BLOCKS, Print, Segment, background::Background};
use std::{
    collections::{HashMap, VecDeque},
    fs,
    path::Path,
    sync::Arc,
};

const STRIDE: usize = 8;
const REPEAT: usize = 256;

struct Entry {
    blocks: usize,
    anchors: Vec<u64>,
    uses: u32,
    last: u64,
    prev: u64,
    next: u64,
}

// Keep one locator per eight blocks. A locator can request a load, never
// authorize a stored beat. The hot library verifies PCM alignment separately.
#[derive(Default)]
struct Index {
    entries: HashMap<u64, Entry>,
    anchors: HashMap<u64, (u64, usize)>,
    blocks: usize,
}

impl Index {
    fn victims(&self, incoming: usize) -> Vec<u64> {
        let mut blocks = self.blocks + incoming;
        let mut expired = vec![];
        if blocks > MAX_BLOCKS {
            let mut ranked: Vec<_> = self.entries.iter().collect();
            ranked.sort_unstable_by_key(|(_, e)| (e.uses, e.last));
            for (&id, e) in ranked {
                blocks -= e.blocks;
                expired.push(id);
                if blocks <= MAX_BLOCKS {
                    break;
                }
            }
        }
        expired
    }

    fn remove(&mut self, id: u64) {
        let Some(old) = self.entries.remove(&id) else {
            return;
        };
        self.blocks -= old.blocks;
        for key in old.anchors {
            if self.anchors.get(&key).is_some_and(|v| v.0 == id) {
                self.anchors.remove(&key);
            }
        }
    }

    fn add(&mut self, id: u64, prev: u64, next: u64, prints: &[Print], last: u64) {
        let mut anchors = Vec::with_capacity(prints.len().div_ceil(STRIDE));
        for (i, p) in prints.iter().enumerate().step_by(STRIDE) {
            if p.rms > 0.0001 {
                anchors.push(p.anchor);
                self.anchors
                    .insert(p.anchor, (id, i * HOP + p.offset as usize));
            }
        }
        self.blocks += prints.len();
        self.entries.insert(
            id,
            Entry {
                blocks: prints.len(),
                anchors,
                uses: 0,
                last,
                prev,
                next,
            },
        );
    }

    fn successor(&self, id: u64) -> Option<u64> {
        let entry = self.entries.get(&id)?;
        if self.entries.contains_key(&entry.next) {
            return Some(entry.next);
        }
        self.entries
            .iter()
            .find_map(|(&key, e)| (e.prev == id).then_some(key))
    }
}

#[derive(Default)]
pub(super) struct Retention {
    disk: Index,
    history: Index,
    fifo: VecDeque<u64>,
    clock: u64,
    loading: Vec<u64>,
    current: u64,
    run: usize,
}

impl Retention {
    pub fn open(dir: Option<&Path>) -> Self {
        let mut state = Self::default();
        let Some(dir) = dir else { return state };
        let mut paths: Vec<_> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "bin"))
            .collect();
        paths.sort();
        // Bound even an oversized directory left by interrupted writes.
        for path in paths.into_iter().rev() {
            if let Some((id, prev, next, prints, _, _)) = Segment::header(&path) {
                if state.disk.blocks + prints.len() > MAX_BLOCKS {
                    continue;
                }
                state.clock = state.clock.max(id);
                state.disk.add(id, prev, next, &prints, id);
            }
        }
        state
    }

    pub fn forget(&mut self, s: &Segment) {
        if self.disk.entries.contains_key(&s.id) || s.path.is_some() {
            return;
        }
        while self.history.blocks + s.prints.len() > MAX_BLOCKS {
            self.history.remove(self.fifo.pop_front().unwrap());
        }
        self.history.add(s.id, 0, 0, &s.prints, 0);
        self.fifo.push_back(s.id);
    }

    // Count distinct peaks at the same sample offset in the prior recording.
    // This works even when the start of a long song has left the RAM window.
    pub fn repeated(&self, prints: &[Print]) -> bool {
        let mut votes = HashMap::new();
        for (i, p) in prints.iter().enumerate() {
            if let Some(&(id, old)) = self.history.anchors.get(&p.anchor) {
                let delta = (i * HOP + p.offset as usize) as isize - old as isize;
                let (first, count) = votes.entry((id, delta)).or_insert((i, 0));
                *count += 1;
                if *count >= 12 && i - *first >= REPEAT.max(prints.len() / 2) {
                    return true;
                }
            }
        }
        false
    }

    pub fn lookup(&self, p: Print) -> Option<u64> {
        self.disk.anchors.get(&p.anchor).map(|v| v.0)
    }

    pub fn load(&mut self, id: u64, bg: &Background) {
        if self.loading.len() < 4 && !self.loading.contains(&id) && bg.load(id) {
            self.loading.push(id);
        }
    }

    pub fn received(&mut self, id: u64, valid: bool) -> bool {
        self.loading.retain(|&key| key != id);
        if !valid {
            self.disk.remove(id);
        }
        self.disk.entries.contains_key(&id)
    }

    pub fn reset(&mut self) {
        self.current = 0;
        self.run = 0;
    }

    pub fn observe(&mut self, s: &Arc<Segment>, bg: &Background) -> Option<u64> {
        if self.current != s.id {
            self.reset();
            self.current = s.id;
        }
        self.run += 1;
        if self.run == 16 {
            self.clock = self.clock.saturating_add(1);
            if let Some(e) = self.disk.entries.get_mut(&s.id) {
                e.uses = e.uses.saturating_add(1);
                e.last = self.clock;
                return self.disk.successor(s.id);
            }
        }
        if self.run == REPEAT.max(s.prints.len().div_ceil(2)) {
            self.promote(s, bg);
        }
        None
    }

    pub fn promote(&mut self, s: &Arc<Segment>, bg: &Background) {
        if !bg.persistent() || s.path.is_some() || self.disk.entries.contains_key(&s.id) {
            return;
        }
        // This is a music heuristic, not a speech classifier. Require both
        // rhythmic confidence and attacks, even for a confirmed repeat.
        let mut confident = 0;
        let mut attacks = 0;
        for i in 0..s.prints.len() {
            let Some(frame) = s.track.at(((i + 1) * HOP - 1) as u64) else {
                continue;
            };
            if frame.rms > 0.0001 && frame.rhythm.is_some_and(|r| r.confidence >= 0.5) {
                confident += 1;
            }
            if frame.attack > 0.002 {
                attacks += 1;
            }
        }
        if confident < REPEAT / 2 || confident * 4 < s.prints.len() || attacks < 4 {
            return;
        }
        let expired = self.disk.victims(s.prints.len());
        if !bg.save(s.clone(), expired.clone()) {
            return;
        }
        for id in expired {
            self.disk.remove(id);
        }
        self.clock = self.clock.saturating_add(1);
        self.disk.add(s.id, s.prev, s.next, &s.prints, self.clock);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system_cache::CHUNK;

    #[test]
    fn full_cache_protects_frequent_and_recent_replays() {
        let mut index = Index::default();
        for id in 1..=(MAX_BLOCKS / CHUNK) as u64 {
            let prints = vec![
                Print {
                    anchor: id,
                    check: 0,
                    offset: 0,
                    rms: 0.1
                };
                CHUNK
            ];
            index.add(id, 0, 0, &prints, id);
        }
        index.entries.get_mut(&1).unwrap().uses = 3;
        index.entries.get_mut(&2).unwrap().last = 1000;
        assert!(index.victims(0).is_empty());
        assert_eq!(index.victims(CHUNK), vec![3]);
        index.remove(3);
        assert!(!index.anchors.contains_key(&3));
        assert!(index.victims(CHUNK).is_empty());
        assert_eq!(index.blocks, MAX_BLOCKS - CHUNK);
    }
}
