//! Replica-local page ownership. A table is moved, never cloned. Only the
//! scheduler mutates tables, and only between synchronized model steps.
use crate::model::cache::BLOCK;
use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, RwLock},
};

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
struct Page {
    index: u32,
    generation: u64,
}

// One pool belongs to one loaded model/tokenizer revision. A parent handle
// identifies the entire preceding path, including its allocation generation.
type Key = (u64, Option<Page>, [u32; BLOCK]);

type PrefixIndex = RwLock<HashMap<Key, Page>>;

fn walk(index: &HashMap<Key, Page>, ids: &[u32], scope: u64, mut hit: impl FnMut(Page)) {
    let mut parent = None;
    // At least the final prompt token must be executed to obtain logits.
    for &tokens in ids[..ids.len().saturating_sub(1)].as_chunks::<BLOCK>().0 {
        let Some(&page) = index.get(&(scope, parent, tokens)) else {
            break;
        };
        hit(page);
        parent = Some(page);
    }
}

/// Routers can only query a length. The handle retains neither tokens nor
/// pins after the owner exits. Contention counts as an advisory cache miss.
#[cfg(feature = "cuda")]
pub(crate) struct PrefixHints(std::sync::Weak<PrefixIndex>);

#[cfg(feature = "cuda")]
impl PrefixHints {
    pub(crate) fn estimate(&self, ids: &[u32], scope: Option<u64>) -> usize {
        let Some(scope) = scope else { return 0 };
        let Some(index) = self.0.upgrade() else {
            return 0;
        };
        let Ok(index) = index.try_read() else {
            return 0;
        };
        let mut tokens = 0;
        walk(&index, ids, scope, |_| tokens += BLOCK);
        tokens
    }
}

#[derive(Default)]
struct Meta {
    generation: u64,
    users: usize,
    key: Option<Key>,
    children: usize,
}

#[derive(Debug, Default)]
pub(crate) struct Table {
    pages: Vec<Page>,
    promised: usize,
    indexed: usize,
    scope: Option<u64>,
}

impl Table {
    pub fn cached(&self) -> usize {
        self.indexed * BLOCK
    }
    #[cfg(feature = "cuda")]
    pub fn generations(&self) -> impl Iterator<Item = u64> + '_ {
        self.pages.iter().map(|p| p.generation)
    }
    pub fn indices(&self) -> impl Iterator<Item = u32> + '_ {
        self.pages.iter().map(|p| p.index)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PageStats {
    pub free: usize,
    pub live: usize,
    pub idle: usize,
    /// Future capacity charged against free and evictable pages.
    pub reserved: usize,
    pub evictions: u64,
}

pub(crate) struct Pool {
    meta: Vec<Meta>,
    free: Vec<u32>,
    index: Arc<PrefixIndex>,
    leaves: BTreeSet<u32>,
    idle: usize,
    promised: usize,
    evictions: u64,
}

impl Pool {
    pub fn new(count: u32) -> Self {
        Self {
            meta: (0..count).map(|_| Meta::default()).collect(),
            free: (0..count).rev().collect(),
            index: Arc::default(),
            leaves: BTreeSet::new(),
            idle: 0,
            promised: 0,
            evictions: 0,
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn hints(&self) -> PrefixHints {
        PrefixHints(Arc::downgrade(&self.index))
    }

    pub fn stats(&self) -> PageStats {
        PageStats {
            free: self.free.len(),
            live: self.meta.len() - self.free.len() - self.idle,
            idle: self.idle,
            reserved: self.promised,
            evictions: self.evictions,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn charged(&self, t: &Table) -> usize {
        t.pages.len() + t.promised
    }

    pub fn available(&self) -> usize {
        self.free.len() + self.idle - self.promised
    }

    /// Recheck the entire candidate path before charging a single page.
    pub fn admit(&mut self, ids: &[u32], scope: Option<u64>, target: usize) -> Option<Table> {
        let mut table = Table {
            scope,
            ..Table::default()
        };
        if let Some(scope) = scope {
            let index = self.index.read().unwrap_or_else(|e| e.into_inner());
            walk(&index, ids, scope, |page| table.pages.push(page));
        }
        table.indexed = table.pages.len();
        let idle_hits = table
            .indices()
            .filter(|&p| self.meta[p as usize].users == 0)
            .count();
        table.promised = target.div_ceil(BLOCK).checked_sub(table.indexed)?;
        if table.promised + idle_hits > self.available() {
            return None;
        }
        for p in &table.pages {
            let meta = &mut self.meta[p.index as usize];
            if meta.users == 0 {
                self.idle -= 1;
                self.leaves.remove(&p.index);
            }
            meta.users += 1;
        }
        self.promised += table.promised;
        Some(table)
    }

    pub fn reserve(&mut self, t: &mut Table, end: usize) -> bool {
        let need = end
            .div_ceil(BLOCK)
            .saturating_sub(t.pages.len() + t.promised);
        if need > self.available() {
            return false;
        }
        self.promised += need;
        t.promised += need;
        true
    }

    #[cfg(feature = "cuda")]
    pub fn private(&self, t: &Table, valid: usize) -> bool {
        valid > 0
            && t.pages.len() == valid.div_ceil(BLOCK)
            && t.pages.iter().all(|p| {
                let m = &self.meta[p.index as usize];
                m.users == 1 && m.key.is_none() && m.generation == p.generation
            })
    }

    pub fn exclusive(&self, t: &Table) -> usize {
        t.promised
            + t.indices()
                .filter(|&p| self.meta[p as usize].users == 1)
                .count()
    }

    // Only idle leaves can disappear. Otherwise a descendant could match
    // after its parent's physical slot had been recycled.
    fn evict(&mut self) -> Option<u32> {
        let p = self.leaves.pop_first()?;
        let key = self.meta[p as usize].key.take()?;
        self.index
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        if let Some(parent) = key.1 {
            let meta = &mut self.meta[parent.index as usize];
            meta.children -= 1;
            if meta.children == 0 && meta.users == 0 {
                self.leaves.insert(parent.index);
            }
        }
        self.idle -= 1;
        self.evictions += 1;
        Some(p)
    }

    /// Convert a prior reservation to private writes without charging again.
    pub fn grow(&mut self, t: &mut Table, end: usize) -> Option<()> {
        let count = end.div_ceil(BLOCK);
        if count > t.pages.len() + t.promised {
            return None;
        }
        while t.pages.len() < count {
            let index = self.free.pop().or_else(|| self.evict())?;
            let m = &mut self.meta[index as usize];
            m.users = 1;
            m.generation = m.generation.checked_add(1)?;
            t.pages.push(Page {
                index,
                generation: m.generation,
            });
            t.promised -= 1;
            self.promised -= 1;
        }
        Some(())
    }

    /// Decode-only tail. Prompt reservations and published pages are immutable.
    #[cfg(feature = "cuda")]
    pub fn trim_decode(&mut self, t: &mut Table, end: usize) {
        let keep = end.div_ceil(BLOCK);
        assert!(keep >= t.indexed && keep <= t.pages.len() + t.promised);
        let promised = keep.saturating_sub(t.pages.len());
        self.promised -= t.promised - promised;
        t.promised = promised;
        while t.pages.len() > keep {
            let p = t.pages.pop().expect("length checked");
            let m = &mut self.meta[p.index as usize];
            assert!(m.generation == p.generation && m.users == 1 && m.key.is_none());
            m.users = 0;
            self.free.push(p.index);
        }
    }

    pub fn publish(&mut self, t: &mut Table, ids: &[u32], valid: usize) {
        let Some(scope) = t.scope else { return };
        let blocks = ids[..valid.min(ids.len())].as_chunks::<BLOCK>().0;
        if blocks.len() == t.indexed {
            return;
        }
        let mut index = self.index.write().unwrap_or_else(|e| e.into_inner());
        for &block in &blocks[t.indexed..] {
            let parent = t.pages[..t.indexed].last().copied();
            let key = (scope, parent, block);
            let p = t.pages[t.indexed];
            // Two simultaneous misses may compute the same block. Keep the
            // first canonical path and the other request's private suffix.
            if index.contains_key(&key) {
                break;
            }
            if let Some(parent) = parent {
                self.meta[parent.index as usize].children += 1;
            }
            self.meta[p.index as usize].key = Some(key);
            index.insert(key, p);
            t.indexed += 1;
        }
    }

    pub fn release(&mut self, t: Table) {
        self.promised -= t.promised;
        for p in t.pages {
            let m = &mut self.meta[p.index as usize];
            assert_eq!(m.generation, p.generation);
            m.users -= 1;
            if m.users == 0 {
                if m.key.is_some() {
                    self.idle += 1;
                    if m.children == 0 {
                        self.leaves.insert(p.index);
                    }
                } else {
                    self.free.push(p.index);
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_is_atomic_and_exact_hits_leave_a_suffix() {
        let mut pool = Pool::new(5);
        let ids = [1; 64];
        let mut a = pool.admit(&ids, Some(7), 64).unwrap();
        assert_eq!(pool.stats().reserved, 4);
        pool.grow(&mut a, 32).unwrap();
        assert_eq!(pool.stats().reserved, 2);
        let before = pool.stats();
        assert!(pool.admit(&ids, Some(7), 64).is_none());
        assert_eq!(pool.stats(), before);
        pool.grow(&mut a, 64).unwrap();
        pool.publish(&mut a, &ids, 64);
        assert!(pool.admit(&ids, Some(9), 64).is_none());
        let mut b = pool.admit(&ids, Some(7), 64).unwrap();
        assert_eq!(b.cached(), 48);
        pool.grow(&mut b, 64).unwrap();
        assert_eq!(&a.pages[..3], &b.pages[..3]);
        assert_ne!(a.pages[3], b.pages[3]);
        pool.release(a);
        assert_eq!(pool.stats().idle, 1);
        let old = b.pages[0];
        assert_eq!(pool.exclusive(&b), 4);
        assert!(!pool.reserve(&mut b, 96));
        pool.release(b);
        assert_eq!(pool.stats().idle, 4);
        let mut c = pool.admit(&[2; 80], None, 80).unwrap();
        pool.grow(&mut c, 80).unwrap();
        assert_ne!(pool.meta[old.index as usize].generation, old.generation);
        assert_eq!(pool.stats().evictions, 4);
        pool.release(c);
        assert_eq!(pool.stats().free, 5);
    }

    #[test]
    fn random_reservations_and_release_conserve_pages() {
        let mut pool = Pool::new(31);
        let mut active = Vec::new();
        let mut seed = 91u32;
        for i in 0..10000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if !active.is_empty() && seed % 5 < 2 {
                let victim = active.swap_remove(seed as usize % active.len());
                pool.release(victim);
            } else {
                let n = (seed % 97 + 1) as usize;
                let ids = vec![seed % 4; n];
                let before = pool.stats();
                if let Some(mut t) = pool.admit(&ids, Some(i % 3), n) {
                    let written = (t.cached() + 1 + (seed as usize % 64)).min(n);
                    pool.grow(&mut t, written).unwrap();
                    pool.publish(&mut t, &ids, written);
                    active.push(t);
                } else {
                    assert_eq!(pool.stats(), before);
                }
            }
            let s = pool.stats();
            assert_eq!(s.live + s.free + s.idle, 31);
            assert_eq!(s.reserved, active.iter().map(|a| a.promised).sum::<usize>());
            assert!(s.reserved <= s.free + s.idle);
            let mut counts = [0; 31];
            for t in &active {
                for p in &t.pages {
                    assert_eq!(pool.meta[p.index as usize].generation, p.generation);
                    counts[p.index as usize] += 1;
                }
            }
            for (n, m) in counts.iter().zip(&pool.meta) {
                assert_eq!(*n, m.users);
            }
        }
        for t in active {
            pool.release(t);
        }
        assert_eq!(pool.available(), 31);
    }
}
