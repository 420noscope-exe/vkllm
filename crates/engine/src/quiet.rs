//! Keeps speed measurements and running models apart.
//!
//! The planner measures each device once ([`crate::placement::probe`]) and
//! one layer of each kind of a model once per type of device
//! (`model::place`), and saves the times. Every load also times the
//! kernels it can choose from (`Kernels::tune`). When the server loads a
//! model while another one answers, those measurements would share the GPUs
//! with it and come out wrong: times too slow, and saved that way, or the
//! slower kernel picked for as long as the model stays loaded. So every forward pass, draft
//! step and image encoding holds [`step`], which any number of models can
//! hold at once, and a measurement holds [`measuring`], which waits for the
//! steps under way and makes the next ones wait until it is done.
//!
//! Neither may be taken by a thread that already holds one: a measurement
//! that waits in between would never get its turn, nor would they.

use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

static RUNNING: RwLock<()> = RwLock::new(());

/// Held while a model computes. Waits for a measurement under way.
pub(crate) fn step() -> RwLockReadGuard<'static, ()> {
    RUNNING.read().unwrap_or_else(|e| e.into_inner())
}

/// Held while speeds are measured: no other model of this process computes.
pub(crate) fn measuring() -> RwLockWriteGuard<'static, ()> {
    RUNNING.write().unwrap_or_else(|e| e.into_inner())
}
