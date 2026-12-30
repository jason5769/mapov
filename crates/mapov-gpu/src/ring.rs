//! A fixed ring of buffer sets, so the CPU fills batch N+1 while the GPU runs batch N
//! (`AGENTS.md` §4.3, point 4).
//!
//! Every set is always in exactly one place: **free** (host-owned, inside the ring) or
//! **pending** (moved into a [`Submission`], unreachable until its fence is waited on).
//! The ring never allocates after construction, so its memory is bounded by
//! `depth × set size`, independent of how many batches flow through it (§2.2).

use std::collections::VecDeque;

use crate::backend::{GpuBackend, GpuError, Submission};

/// A ring of `depth` buffer sets for backend `B`. Each pending submission carries a tag
/// `T` (e.g. which jobs it computes) that is handed back with its buffers on completion.
pub struct BufferRing<B: GpuBackend, T> {
    free: Vec<Vec<B::Buffer>>,
    pending: VecDeque<(T, B::Submission)>,
    depth: usize,
}

impl<B: GpuBackend, T> BufferRing<B, T> {
    /// Builds a ring from pre-allocated sets. Every set must have the same layout (the
    /// kernel's bindings, in order). Depth is `sets.len()`; 2–3 is the intended range.
    pub fn new(sets: Vec<Vec<B::Buffer>>) -> Self {
        let depth = sets.len();
        Self {
            free: sets,
            pending: VecDeque::with_capacity(depth),
            depth,
        }
    }

    /// Number of buffer sets.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Number of submissions in flight.
    pub fn in_flight(&self) -> usize {
        self.pending.len()
    }

    /// Takes a free, host-owned set. If none is free, waits for the oldest submission
    /// first and passes its tag and buffers to `on_done` (to read the results), then
    /// returns that set.
    ///
    /// Returns `Ok(None)` only for a ring of depth 0.
    pub fn acquire<E: From<GpuError>>(
        &mut self,
        mut on_done: impl FnMut(T, &mut [B::Buffer]) -> Result<(), E>,
    ) -> Result<Option<Vec<B::Buffer>>, E> {
        if let Some(set) = self.free.pop() {
            return Ok(Some(set));
        }
        let Some((tag, sub)) = self.pending.pop_front() else {
            return Ok(None);
        };
        // A failed wait means the device is lost; the set is gone with the submission
        // and the strategy using this ring is unusable anyway.
        let mut set = sub.wait()?;
        if let Err(e) = on_done(tag, &mut set) {
            self.free.push(set);
            return Err(e);
        }
        Ok(Some(set))
    }

    /// Records a submission made with a set from [`Self::acquire`].
    pub fn push(&mut self, tag: T, submission: B::Submission) {
        self.pending.push_back((tag, submission));
    }

    /// Returns a set that was acquired but not submitted (e.g. after an error).
    pub fn give_back(&mut self, set: Vec<B::Buffer>) {
        self.free.push(set);
    }

    /// Waits for every pending submission, oldest first, passing each to `on_done`.
    /// Afterwards all sets are free.
    pub fn drain<E: From<GpuError>>(
        &mut self,
        mut on_done: impl FnMut(T, &mut [B::Buffer]) -> Result<(), E>,
    ) -> Result<(), E> {
        while let Some((tag, sub)) = self.pending.pop_front() {
            let mut set = sub.wait()?;
            let r = on_done(tag, &mut set);
            self.free.push(set);
            r?;
        }
        Ok(())
    }
}
