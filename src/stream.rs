//! Simulated download of the buildings' geometry, as if every building were its own
//! model fetched over the network (the city shares one model today: this measures the
//! cost of a city of distinct buildings).
//!
//! One connection at `mbps`. Each building first gets its lightest level (the coarsest,
//! nearest buildings first), then every building is refined one level at a time toward
//! the level its distance asks for: all the buildings that need their next level `l`
//! are served, nearest first, before any of level `l - 1`. A level, once received,
//! stays (a cache); a building is drawn at the finest level it has, never finer than
//! its distance asks for, and not at all before its first level arrives.
//!
//! `direct` mode: after the lightest level, a building jumps straight to the level its
//! distance asks for (no intermediate levels), nearest first.

use crate::structure::LODS;
use rustc_hash::FxHashMap;

/// Global median download speed of fixed broadband (Speedtest Global Index, May 2026).
pub const MEDIAN_MBPS: f64 = 125.0;

pub struct Stream {
    pub on: bool,
    /// After the lightest level, fetch the wanted level at once.
    pub direct: bool,
    pub mbps: f64,
    /// Bytes to download per level.
    pub sizes: [u64; LODS],
    /// Finest level received per building (`LODS`: none).
    have: FxHashMap<u64, u8>,
    /// Requests of this frame: (rank, distance, building, level to fetch); served by
    /// rank, then nearest first.
    wants: Vec<(u8, f32, u64, u8)>,
    /// Bytes the connection could have delivered but nothing was asked yet (carried
    /// while the head of the queue is larger).
    budget: f64,
    /// Seconds since the simulation (re)started, bytes received.
    pub t: f64,
    pub received: u64,
    /// Visible this frame: bytes still missing to reach the wanted levels, buildings
    /// with no level yet.
    pub missing: u64,
    pub waiting: u32,
    /// Times (s) since when every visible building is shown / complete.
    pub all_shown: Option<f64>,
    pub all_done: Option<f64>,
    /// Same for the buildings within `NEAR` m.
    pub near_done: Option<f64>,
}

/// Radius of the "near" milestone (m).
pub const NEAR: f32 = 1000.0;

impl Stream {
    pub fn new(sizes: [u64; LODS], mbps: f64, on: bool, direct: bool) -> Stream {
        Stream {
            on,
            direct,
            mbps,
            sizes,
            have: Default::default(),
            wants: Vec::new(),
            budget: 0.0,
            t: 0.0,
            received: 0,
            missing: 0,
            waiting: 0,
            all_shown: None,
            all_done: None,
            near_done: None,
        }
    }

    /// Forget everything received and start again (or stop: everything is present).
    pub fn restart(&mut self, on: bool, direct: bool) {
        *self = Stream::new(self.sizes, self.mbps, on, direct);
    }

    /// Start of a frame's culling pass.
    pub fn begin(&mut self) {
        self.wants.clear();
        self.missing = 0;
        self.waiting = 0;
    }

    /// A visible building `id` at `dist` (m) wants level `target`: the level to draw it
    /// at, if any. Records what it still needs.
    pub fn draw_level(&mut self, id: u64, dist: f64, target: usize) -> Option<usize> {
        if !self.on {
            return Some(target);
        }
        let have = self.have.get(&id).map_or(LODS, |&l| l as usize);
        if have > target {
            let coarsest = LODS - 1;
            if have == LODS {
                // Everyone's lightest level first.
                self.wants.push((0, dist as f32, id, coarsest as u8));
            } else if self.direct {
                self.wants.push((1, dist as f32, id, target as u8));
            } else {
                // Coarser levels first.
                let next = have - 1;
                self.wants.push(((LODS - next) as u8, dist as f32, id, next as u8));
            }
            self.missing += if self.direct {
                self.sizes[target] + if have == LODS && target < coarsest { self.sizes[coarsest] } else { 0 }
            } else {
                (target..have.min(LODS)).map(|l| self.sizes[l]).sum::<u64>()
            };
        }
        if have == LODS {
            self.waiting += 1;
            None
        } else {
            Some(have.max(target))
        }
    }

    /// End of the frame: the connection delivers `dt` seconds of data, in order.
    pub fn end(&mut self, dt: f64) {
        if !self.on {
            return;
        }
        let visible_any = self.wants.len() as u32 + self.waiting > 0 || !self.have.is_empty();
        // Milestones; cleared when new buildings come into view (the city streams in
        // too), so the last one printed is the one that holds.
        if self.waiting > 0 {
            self.all_shown = None;
        } else if visible_any && self.all_shown.is_none() {
            self.all_shown = Some(self.t);
            eprintln!("stream: every visible building shown after {:.2} s ({:.2} MB)", self.t, self.received as f64 / 1e6);
        }
        if self.wants.iter().any(|w| w.1 < NEAR) {
            self.near_done = None;
        } else if visible_any && self.near_done.is_none() {
            self.near_done = Some(self.t);
            eprintln!("stream: every building within {NEAR} m at its level after {:.2} s ({:.2} MB)", self.t, self.received as f64 / 1e6);
        }
        if !self.wants.is_empty() {
            self.all_done = None;
        } else {
            if visible_any && self.all_done.is_none() {
                self.all_done = Some(self.t);
                eprintln!("stream: every visible building at its level after {:.2} s ({:.2} MB)", self.t, self.received as f64 / 1e6);
            }
            self.budget = 0.0;
            return;
        }
        self.t += dt;
        self.wants.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        self.budget += self.mbps * 1e6 / 8.0 * dt;
        for &(_, _, id, next) in &self.wants {
            let size = self.sizes[next as usize] as f64;
            if size > self.budget {
                break;
            }
            self.budget -= size;
            self.received += size as u64;
            self.have.insert(id, next);
        }
    }
}
