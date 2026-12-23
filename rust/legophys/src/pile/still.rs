//! Contacts of pairs that have not moved (opt-in, LEGOPHYS_STILL_PAIRS=1).
//!
//! Contact detection starts from the last tick's result, so on a pile that lies still it can return slightly different
//! rows every tick, and it is most of the cost of such a tick. While neither piece of a pair has moved since its contacts
//! were found, those contacts are kept as they are, with the impulses of the last solve as warm start.
//!
//! Motion is measured from the pose the contacts were found at, not from the last tick, so it cannot add up unseen. The
//! limits are the rounding of the single-precision poses that detection works with.
use super::*;
use std::collections::HashMap;

/// Largest shift (mm) and turn (rad) that detection could not resolve anyway at 100-300 mm from the origin.
const MOVED: (f64, f64) = (2e-5, 5e-7);
/// Faster pieces (mm/s, rad/s) are always looked at: some rows depend on where a piece is heading.
const SLOW: (f64, f64) = (1e-2, 1e-3);

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
struct Found {
    poses: [Isometry3<f64>; 2],
    prediction: f32,
    /// Manifolds that stay in the pair, and those added for one tick only.
    own: usize,
    added: Vec<ContactManifold<(), V>>,
}

/// By body pair; belongs to the world (rest.rs).
#[derive(Default)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Pairs(HashMap<(usize, usize), Found>);

pub(crate) fn on() -> bool {
    crate::env_flag!("LEGOPHYS_STILL_PAIRS")
}

/// Pieces slow enough to be considered; the fixed body always is.
pub(crate) fn slow(bodies: &[Body]) -> Vec<bool> {
    bodies.iter().map(|b| b.velocity.amax() <= SLOW.0 && b.spin.amax() <= SLOW.1).collect()
}

fn same(a: &Isometry3<f64>, b: &Isometry3<f64>) -> bool {
    (a.translation.vector - b.translation.vector).amax() <= MOVED.0
        && {
            // Quaternions of nearby turns differ by half the angle, up to an overall sign.
            let (p, q) = (a.rotation.coords, b.rotation.coords);
            (p - q).amax().min((p + q).amax()) <= 0.5 * MOVED.1
        }
}

impl Pairs {
    #[cfg(feature = "python")]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Forget pairs that left the contact cache; without its manifolds a pair starts anew.
    pub fn keep(&mut self, cache: &BTreeMap<(usize, usize), Pair>) {
        self.0.retain(|key, _| cache.contains_key(key));
    }

    /// Give an unmoved pair its contacts back: the number of one-tick manifolds appended, or None to look again.
    pub fn reuse(&self, key: (usize, usize), pair: &mut Pair, poses: &[Isometry3<f64>], prediction: f32) -> Option<usize> {
        let found = self.0.get(&key)?;
        let unmoved = same(&found.poses[0], &poses[key.0]) && same(&found.poses[1], &poses[key.1]);
        if !unmoved || pair.manifolds.len() != found.own || (prediction - found.prediction).abs() > 0.01 * found.prediction {
            return None;
        }
        for m in &found.added {
            let mut m = m.clone();
            for p in &mut m.points {
                // The curved-support row starts from its last impulse, as when it is found anew.
                p.data = pair.curved_warm.iter().find(|w| w.0 == m.subshape1 && w.1 == m.subshape2 && (w.2 - p.local_p1).norm() < 0.1).map_or(V::zeros(), |w| w.3);
            }
            pair.manifolds.push(m);
        }
        Some(found.added.len())
    }

    /// Remember what detection found; the last `added` manifolds are for this tick only.
    pub fn found(&mut self, key: (usize, usize), pair: &Pair, poses: &[Isometry3<f64>], prediction: f32, added: usize) {
        let own = pair.manifolds.len() - added;
        self.0.insert(key, Found { poses: [poses[key.0], poses[key.1]], prediction, own, added: pair.manifolds[own..].to_vec() });
    }
}
