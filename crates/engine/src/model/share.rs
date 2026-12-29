//! Several models on the same devices at once: how much of them each one
//! gets ([`Sharing`], [`shared_ctx`]) and how a load says that there isn't
//! room beside the others ([`NoRoom`]).
//!
//! A model that has the devices to itself takes the longest context they
//! hold (see [`default_ctx`]), often all of their VRAM. Models meant to stay
//! loaded together each plan for their share of the VRAM instead, and for
//! devices of their own where the VRAM allows it, so that they rarely wait
//! for each other. Nothing here splits a device's time: models on the same
//! one take turns, one submission after another.

use super::default_ctx;
use crate::placement::AUTO_CTX_MIN;

/// Shortest automatic context a model's share of the VRAM comes to, unless
/// the devices give a model alone less.
pub const SHARED_CTX_MIN: usize = 16384;

/// An automatic context this long is always worth loading a model with beside
/// others, however long its share of the VRAM would allow.
pub const LEAST_CTX_MAX: usize = 32768;

/// The other models on the devices, for [`super::LoadOptions::sharing`]. By
/// default there are none.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sharing {
    /// Models the VRAM is shared out between, this one included: from two
    /// up, an automatic context is wanted no longer than [`shared_ctx`], and
    /// the planner leaves devices to those that aren't loaded yet (see
    /// [`crate::placement`]). 0 or 1: this one may take all of it.
    pub models: usize,
    /// Models loaded now. With any, this one must fit in the VRAM they
    /// leave, with at least [`Sharing::least_ctx`] tokens of context: it is
    /// loaded with nothing in system memory and no experts read from disk,
    /// or not at all ([`NoRoom`]).
    pub others: usize,
    /// Devices the loaded models use, by Vulkan index, and how much of the
    /// time each would be busy with all of them answering (1: one model's
    /// whole share; see [`super::Model::device_shares`]). The planner counts
    /// such a device as that much slower.
    pub busy: Vec<(usize, f64)>,
}

impl Sharing {
    /// With more than one model to share the VRAM, how many are to be loaded
    /// after this one.
    pub fn coming(&self) -> Option<usize> {
        (self.models >= 2).then(|| self.models.saturating_sub(self.others + 1))
    }

    /// How busy the loaded models keep device `index`.
    pub fn busy_on(&self, index: usize) -> f64 {
        self.busy.iter().filter(|b| b.0 == index).map(|b| b.1).sum()
    }

    /// The automatic context wanted on devices with `vram` bytes in all.
    pub fn wanted_ctx(&self, vram: u64) -> usize {
        shared_ctx(vram, self.models)
    }

    /// The shortest automatic context worth loading this model with beside
    /// the others: half of what its share of the VRAM comes to, but no more
    /// than [`LEAST_CTX_MAX`]. With less, one of them makes room for it.
    pub fn least_ctx(&self, vram: u64) -> usize {
        match self.others {
            0 => AUTO_CTX_MIN,
            n => (shared_ctx(vram, self.models.max(n + 1)) / 2).clamp(AUTO_CTX_MIN, LEAST_CTX_MAX),
        }
    }
}

/// Context length when none is asked for and `models` models share devices
/// with `vram` bytes in all: what [`default_ctx`] gives one with its share of
/// them, but at least [`SHARED_CTX_MIN`], and never more than one alone gets.
pub fn shared_ctx(vram: u64, models: usize) -> usize {
    let alone = default_ctx(vram);
    match models {
        0 | 1 => alone,
        n => default_ctx(vram / n as u64).max(SHARED_CTX_MIN).min(alone),
    }
}

/// The error of a load that doesn't fit in the VRAM the loaded models leave
/// (see [`Sharing::others`]): find it with `anyhow::Error::downcast_ref`.
#[derive(Debug)]
pub struct NoRoom(pub String);

impl std::fmt::Display for NoRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no room beside the loaded models: {}", self.0)
    }
}

impl std::error::Error for NoRoom {}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn each_model_gets_its_share_of_the_context() {
        // Alone: as before.
        for vram in [8, 24, 48, 72] {
            assert_eq!(shared_ctx(vram * GIB, 0), default_ctx(vram * GIB));
            assert_eq!(shared_ctx(vram * GIB, 1), default_ctx(vram * GIB));
        }
        // 67 GiB between two: 33 each. Between three: 22, but no less than 16K.
        assert_eq!(shared_ctx(67 * GIB, 2), 32768);
        assert_eq!(shared_ctx(67 * GIB, 3), SHARED_CTX_MIN);
        assert_eq!(shared_ctx(100 * GIB, 2), 262144);
        // Never more than one alone.
        assert_eq!(shared_ctx(16 * GIB, 2), 4096);
        assert_eq!(shared_ctx(30 * GIB, 2), SHARED_CTX_MIN);
    }

    #[test]
    fn a_model_beside_others_gets_at_least_half_its_share() {
        let s = |models, others| Sharing { models, others, busy: Vec::new() };
        assert_eq!(s(0, 0).least_ctx(67 * GIB), AUTO_CTX_MIN);
        assert_eq!(s(2, 0).least_ctx(67 * GIB), AUTO_CTX_MIN);
        assert_eq!(s(0, 1).least_ctx(67 * GIB), 16384);
        assert_eq!(s(2, 1).least_ctx(67 * GIB), 16384);
        assert_eq!(s(2, 2).least_ctx(67 * GIB), 8192);
        assert_eq!(s(0, 1).least_ctx(16 * GIB), AUTO_CTX_MIN);
        assert_eq!(s(2, 1).least_ctx(100 * GIB), LEAST_CTX_MAX);
        assert_eq!([s(0, 1), s(1, 0), s(2, 0), s(2, 1), s(3, 0), s(2, 2)].map(|s| s.coming()), [None, None, Some(1), Some(0), Some(2), Some(0)]);
        // The first model beside none wants everything unless told to share.
        assert_eq!(s(0, 0).wanted_ctx(67 * GIB), 262144);
        assert_eq!(s(2, 0).wanted_ctx(67 * GIB), 32768);
    }

    #[test]
    fn devices_several_models_use_add_up() {
        let s = Sharing { models: 3, others: 2, busy: vec![(3, 1.0), (4, 0.25), (3, 0.5)] };
        assert_eq!((s.busy_on(3), s.busy_on(4), s.busy_on(0)), (1.5, 0.25, 0.0));
    }
}
