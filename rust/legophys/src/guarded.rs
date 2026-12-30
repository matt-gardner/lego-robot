//! parry's contact queries, guarded.
//!
//! parry 0.17 panics now and then (`epa3.rs:317`, no face to expand) when two shapes touch exactly, and once a panic
//! leaves the engine the attempt is lost. The answer of a call that succeeds is passed on unchanged. After a panic the
//! query is repeated without what it remembers, and if that panics as well, with the second shape shifted by less than
//! detection can tell.
use rapier3d::na::{Isometry3, Translation3};
use rapier3d::parry::query::{self, Contact, ContactManifold, ContactManifoldsWorkspace, PersistentQueryDispatcher};
use rapier3d::parry::shape::Shape;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Queries that panicked and were repeated.
pub static PANICS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How far (mm) the second shape is shifted, along each axis in turn.
const SHIFT: f32 = 1e-4;

fn shifted(relative: &Isometry3<f32>) -> impl Iterator<Item = Isometry3<f32>> + '_ {
    [(0, 1.), (1, 1.), (2, 1.), (0, -1.), (1, -1.), (2, -1.)].into_iter().map(move |(axis, sign)| {
        let mut by = Translation3::identity();
        by.vector[axis] = sign * SHIFT;
        by * relative
    })
}

/// The first answer that does not panic: `ask` is given the pose and whether it may use what it remembers.
fn first<T>(relative: &Isometry3<f32>, mut ask: impl FnMut(&Isometry3<f32>, bool) -> T) -> Option<T> {
    if let Ok(answer) = catch_unwind(AssertUnwindSafe(|| ask(relative, true))) {
        return Some(answer);
    }
    PANICS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::iter::once(*relative).chain(shifted(relative)).find_map(|r| catch_unwind(AssertUnwindSafe(|| ask(&r, false))).ok())
}

/// `contact_manifolds` of the dispatcher. Without any answer there is no contact for this tick.
pub(crate) fn manifolds<D: Default + Clone, C: Default + Copy>(
    dispatcher: &impl PersistentQueryDispatcher<D, C>,
    relative: &Isometry3<f32>,
    one: &dyn Shape,
    two: &dyn Shape,
    prediction: f32,
    manifolds: &mut Vec<ContactManifold<D, C>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
) {
    let answer = first(relative, |r, remember| {
        if !remember {
            manifolds.clear();
            *workspace = None;
        }
        dispatcher.contact_manifolds(r, one, two, prediction, manifolds, workspace).unwrap()
    });
    if answer.is_none() {
        manifolds.clear();
        *workspace = None;
    }
}

/// Two convex shapes: fills the given empty manifold, or leaves it empty without any answer.
pub(crate) fn convex<D: Default + Clone, C: Default + Copy>(
    dispatcher: &impl PersistentQueryDispatcher<D, C>,
    relative: &Isometry3<f32>,
    one: &dyn Shape,
    two: &dyn Shape,
    prediction: f32,
    manifold: &mut ContactManifold<D, C>,
) {
    let answer = first(relative, |r, _| {
        manifold.points.clear();
        dispatcher.contact_manifold_convex_convex(r, one, two, None, None, prediction, manifold).unwrap()
    });
    if answer.is_none() {
        manifold.points.clear();
    }
}

/// `query::contact`; None as well if the shapes are not supported.
pub(crate) fn contact(at: &Isometry3<f32>, one: &dyn Shape, other: &Isometry3<f32>, two: &dyn Shape, prediction: f32) -> Option<Contact> {
    first(other, |other, _| query::contact(at, one, other, two, prediction).ok().flatten()).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_is_answered_by_a_repeated_query() {
        let relative = Isometry3::translation(1., 2., 3.);
        // Succeeds at once.
        let mut asked = Vec::new();
        assert_eq!(first(&relative, |r, remember| { asked.push((*r, remember)); 7 }), Some(7));
        assert_eq!(asked, [(relative, true)]);
        // Panics only with what it remembers.
        assert_eq!(first(&relative, |r, remember| { assert!(!remember); *r }), Some(relative));
        // Panics at this very pose.
        let near = first(&relative, |r, _| { assert!(*r != relative); *r }).unwrap();
        let far = (near.translation.vector - relative.translation.vector).norm();
        assert!(far > 0. && far < 2. * SHIFT, "{far}");
        // Panics always.
        assert_eq!(first(&relative, |_, _| -> u8 { panic!("always") }), None);
    }
}
