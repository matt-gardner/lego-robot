//! Exact memos of pure geometric leaf-pair queries (perf only; no physics change).
//!
//! Every memoised function here is a pure function of the two leaf shapes and their f32 relative transform (and,
//! where stated, a band), so a cached value is bitwise the value a recomputation would return. Keys are the leaf
//! `SharedShape` Arc addresses plus the exact bits of the transform; each entry holds clones of both Arcs, so an
//! address cannot be reused by a different shape while its entry lives. The table is bounded (cleared when full):
//! the policy decides only when to recompute, never what is returned. Resting piles repeat the f32 relative
//! transform of 24-39% of pairs tick to tick (DIAG LEGOPHYS_DIAG_REST_SKIP).
//! Opt-in: LEGOPHYS_GEOM_MEMO=1 (measured slower than recomputation on the arm pile scene: the memoised queries
//! cost ~0.3 us each and hit only 26% there; rest88 hits 47%).
use rapier3d::na::{Isometry3, Vector3};
use rapier3d::parry::query::Contact;
use rapier3d::parry::shape::SharedShape;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

const CAP: usize = 1 << 16;

#[derive(Clone)]
enum Value {
    Contact(Option<Contact>),
    Sides(Option<(f32, usize, Vector3<f32>)>, Option<(f32, usize, Vector3<f32>)>),
}

type Key = (u8, usize, usize, [u32; 7]);

thread_local! {
    static MEMO: RefCell<HashMap<Key, (SharedShape, SharedShape, Value)>> = RefCell::new(HashMap::new());
    static STATS: Cell<[u64; 2]> = const { Cell::new([0; 2]) };
}

pub(crate) fn enabled() -> bool {
    crate::env_flag!("LEGOPHYS_GEOM_MEMO")
}

fn key(tag: u8, l1: &SharedShape, l2: &SharedShape, pos: &Isometry3<f32>) -> Key {
    let t = pos.translation.vector;
    let q = pos.rotation.coords;
    (tag, std::sync::Arc::as_ptr(&l1.0) as *const u8 as usize, std::sync::Arc::as_ptr(&l2.0) as *const u8 as usize,
     [t.x, t.y, t.z, q.x, q.y, q.z, q.w].map(f32::to_bits))
}

fn get_or(tag: u8, l1: &SharedShape, l2: &SharedShape, pos: &Isometry3<f32>, f: impl FnOnce() -> Value) -> Value {
    if !enabled() {
        return f();
    }
    let k = key(tag, l1, l2, pos);
    if let Some(v) = MEMO.with(|m| m.borrow().get(&k).map(|e| e.2.clone())) {
        STATS.with(|s| { let mut x = s.get(); x[0] += 1; s.set(x); });
        return v;
    }
    let v = f();
    STATS.with(|s| {
        let mut x = s.get();
        x[1] += 1;
        s.set(x);
        if crate::env_flag!("LEGOPHYS_DIAG_GEOM_MEMO") && (x[0] + x[1]) % 50000 == 0 {
            eprintln!("GEOMMEMO hits {} misses {}", x[0], x[1]);
        }
    });
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() >= CAP {
            m.clear();
        }
        m.insert(k, (l1.clone(), l2.clone(), v.clone()));
    });
    v
}

/// `parry::query::contact(identity, l1, local, l2, 0.)` (Err mapped to None, as every caller treats it).
pub(crate) fn contact0(l1: &SharedShape, l2: &SharedShape, local: &Isometry3<f32>) -> Option<Contact> {
    match get_or(0, l1, l2, local, || {
        Value::Contact(rapier3d::parry::query::contact(&Isometry3::identity(), l1.as_ref(), local, l2.as_ref(), 0.).ok().flatten())
    }) {
        Value::Contact(c) => c,
        _ => unreachable!(),
    }
}

/// (face_side(l1, l2, pos12), face_side(l2, l1, pos12.inverse())) of face_normal::correct_poly.
pub(crate) fn face_sides(
    l1: &SharedShape,
    l2: &SharedShape,
    pos12: &Isometry3<f32>,
    f: impl FnOnce() -> (Option<(f32, usize, Vector3<f32>)>, Option<(f32, usize, Vector3<f32>)>),
) -> (Option<(f32, usize, Vector3<f32>)>, Option<(f32, usize, Vector3<f32>)>) {
    match get_or(1, l1, l2, pos12, || { let (a, b) = f(); Value::Sides(a, b) }) {
        Value::Sides(a, b) => (a, b),
        _ => unreachable!(),
    }
}

/// (hits, misses) on this thread.
pub(crate) fn stats() -> [u64; 2] {
    STATS.with(|s| s.get())
}
