//! Groups whose tick changes nothing are left out until something reaches them (LEGOPHYS_NO_SLEEP=1 turns this off).
//!
//! With LEGOPHYS_REST_REUSE and LEGOPHYS_STILL_PAIRS a pile at rest keeps its contacts and its solution, but every tick
//! still copied, rebuilt, sorted and compared all of them. A tick is a function of the state it starts from. If a group
//! of pieces starts and ends one with the same bits in every pose, speed, contact and warm start, the next tick does
//! the same again, so it can be left out: the result is the same to the last bit. This is not sleeping by a threshold.
//!
//! A group is let out after two such ticks: one in which its pieces did not change, and one in which its contacts were
//! compared as well. It is taken in again, within the same tick, as soon as another piece gets a contact with it or the
//! arm comes near, and whenever its poses or speeds are not the remembered ones.
use super::*;
use crate::impulse_ledger::PairImpulse;
use std::{collections::HashMap, sync::Arc};

/// Ticks between two attempts to let a group out, at most.
const LONGEST_WAIT: u32 = 64;
/// How much farther (mm) than its joints' present speeds say the arm may come within a tick.
const ARM_REACH: f64 = 10.;

/// Contacts of a pair, and warm starts of its curved rows.
type Contacts = (Vec<ContactManifold<(), V>>, Vec<(u32, u32, rapier3d::na::Point3<f32>, V)>);

#[derive(Default)]
pub(crate) struct Sleep {
    /// By body: 0 if it takes part, else 1 + the lowest body of its group.
    pub out: Vec<usize>,
    /// Bodies whose contacts are compared in this tick.
    trial: Vec<bool>,
    wait: Vec<(u32, u32)>,
    /// Deepest overlap (mm) among the contacts of each body.
    depth: Vec<f32>,
    /// Bodies solved in this tick.
    pub solved: Vec<bool>,
    /// Contacts of this tick, by their bodies.
    links: Vec<[usize; 2]>,
    /// Pairs under comparison: contacts as the tick began, and warm starts of curved rows.
    before: HashMap<(usize, usize), Option<Contacts>>,
    /// Pairs that take part, as the tick began.
    pub undo: BTreeMap<(usize, usize), Pair>,
    poses: Vec<Isometry3<f64>>,
    /// Ledger rows of the groups left out, in the ledger's order.
    held: Arc<Vec<PairImpulse>>,
    ledger: bool,
    /// The arm reached a group that was left out: the tick is not valid.
    pub reached: bool,
}

pub(crate) fn on() -> bool {
    !crate::env_flag!("LEGOPHYS_NO_SLEEP") && !crate::realtime() && rest::on() && still::on() && rest::stands_still()
}

fn same_pose(a: &Isometry3<f64>, b: &Isometry3<f64>) -> bool {
    bits(&a.translation.vector, &b.translation.vector) && a.rotation.coords.iter().zip(b.rotation.coords.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn bits(a: &V, b: &V) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn stands(b: &Body) -> bool {
    bits(&b.velocity, &V::zeros()) && bits(&b.spin, &V::zeros())
}

fn same_manifold(a: &ContactManifold<(), V>, b: &ContactManifold<(), V>) -> bool {
    a.subshape1 == b.subshape1
        && a.subshape2 == b.subshape2
        && a.local_n1 == b.local_n1
        && a.local_n2 == b.local_n2
        && a.subshape_pos1 == b.subshape_pos1
        && a.subshape_pos2 == b.subshape_pos2
        && a.points.len() == b.points.len()
        && a.points.iter().zip(&b.points).all(|(p, q)| {
            p.local_p1 == q.local_p1 && p.local_p2 == q.local_p2 && p.dist.to_bits() == q.dist.to_bits() && p.fid1 == q.fid1 && p.fid2 == q.fid2 && bits(&p.data, &q.data)
        })
}

impl Sleep {
    fn resize(&mut self, n: usize) {
        let ledger = self.ledger;
        *self = Self { ledger, out: vec![0; n], trial: vec![false; n], wait: vec![(0, 0); n], depth: vec![0.; n], solved: vec![false; n], ..Self::default() };
    }

    fn any_out(&self) -> bool {
        self.out.iter().any(|&g| g != 0)
    }

    /// Both bodies are left out; the table goes with either.
    pub fn both_out(&self, a: usize, b: usize) -> bool {
        self.out.get(b).is_some_and(|&g| g != 0) && (a == 0 || self.out[a] != 0)
    }

    /// Before the tick: take in again what somebody else moved, what the arm may reach, and everything if the impulse
    /// ledger was switched.
    pub fn begin(&mut self, poses: &[Isometry3<f64>], bodies: &[Body], ledger: bool, near_arm: impl Fn(usize) -> bool) {
        if self.out.len() != bodies.len() || self.ledger != ledger {
            self.resize(bodies.len());
        }
        self.ledger = ledger;
        self.reached = false;
        for b in 1..bodies.len() {
            if self.out[b] != 0 && !(same_pose(&poses[b], &self.poses[b]) && stands(&bodies[b]) && !near_arm(b)) {
                self.take_in(self.out[b]);
            }
        }
        self.solved.fill(false);
        self.links.clear();
        self.before.clear();
        self.undo.clear();
        for b in 0..bodies.len() {
            if self.out[b] == 0 {
                self.depth[b] = 0.;
            }
        }
    }

    /// Everything takes part again.
    pub fn take_in_all(&mut self) {
        self.resize(self.out.len());
    }

    /// The bodies of this group take part again.
    fn take_in(&mut self, group: usize) -> Vec<usize> {
        let members: Vec<usize> = (0..self.out.len()).filter(|&b| self.out[b] == group).collect();
        for &b in &members {
            self.out[b] = 0;
            self.wait[b] = (0, 0);
            self.trial[b] = false;
        }
        let held = self.held.iter().filter(|r| r.b.body_id.is_none_or(|b| self.out[b] != 0)).cloned().collect();
        self.held = Arc::new(held);
        members
    }

    /// Take in the group of body `b`, in the middle of a tick: the pairs (second, first body) that were passed over so far.
    pub fn take_in_now(&mut self, b: usize, cache: &BTreeMap<(usize, usize), Pair>) -> Vec<(usize, usize)> {
        let was: Vec<bool> = self.out.iter().map(|&g| g != 0).collect();
        let members = self.take_in(self.out[b]);
        members.iter().for_each(|&b| self.depth[b] = 0.);
        let mut pairs: Vec<(usize, usize)> = members
            .iter()
            .flat_map(|&x| (0..was.len()).filter(|&y| y != x && (y == 0 || was[y])).map(move |y| (x.max(y), x.min(y))).collect::<Vec<_>>())
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        for &(b, a) in &pairs {
            if let Some(pair) = cache.get(&(a, b)) {
                self.undo.insert((a, b), pair.clone());
            }
        }
        pairs
    }

    pub fn comparing(&self, a: usize, b: usize) -> bool {
        self.trial.get(b).is_some_and(|&t| t) && (a == 0 || self.trial[a] || self.out[a] != 0) || a != 0 && self.trial.get(a).is_some_and(|&t| t) && self.out[b] != 0
    }

    /// A pair under comparison: its contacts before anything touched them, or None if they were found anew.
    pub fn note(&mut self, key: (usize, usize), contacts: Option<Contacts>) {
        self.before.insert(key, contacts);
    }

    /// The bodies between which there are contacts, and how deep they overlap.
    pub fn contact(&mut self, pair: [usize; 2], depth: f32) {
        if self.links.last() != Some(&pair) {
            self.links.push(pair);
        }
        for b in pair {
            self.depth[b] = self.depth[b].max(depth);
        }
    }

    /// Deepest overlap among the groups left out.
    pub fn deepest(&self) -> f32 {
        (0..self.out.len()).filter(|&b| self.out[b] != 0).map(|b| self.depth[b]).fold(0., f32::max)
    }

    /// After a valid tick: let out the groups that it did not change.
    pub fn end(&mut self, started: &[Isometry3<f64>], speeds: &[(V, V)], poses: &[Isometry3<f64>], bodies: &[Body], cache: &BTreeMap<(usize, usize), Pair>) {
        let n = bodies.len();
        self.undo.clear();
        let quiet: Vec<bool> = (0..n)
            .map(|b| {
                b > 0 && self.out[b] == 0 && !self.solved[b] && bits(&speeds[b].0, &V::zeros()) && bits(&speeds[b].1, &V::zeros()) && stands(&bodies[b])
                    && same_pose(&started[b], &poses[b])
            })
            .collect();
        if self.any_out() && self.ledger {
            crate::impulse_ledger::hold(self.held.clone());
        }
        if !quiet.iter().any(|&q| q) {
            self.trial.fill(false);
            return;
        }
        let mut root: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for &[a, b] in self.links.iter().filter(|l| l[0] != 0) {
            let (x, y) = (find(&mut root, a), find(&mut root, b));
            root[x.max(y)] = x.min(y);
        }
        let mut same = vec![true; n];
        for (key, before) in self.before.drain() {
            let unchanged = before.is_some_and(|(manifolds, warm)| {
                cache.get(&key).is_some_and(|p| {
                    p.manifolds.len() == manifolds.len()
                        && p.manifolds.iter().zip(&manifolds).all(|(x, y)| same_manifold(x, y))
                        && p.curved_warm.len() == warm.len()
                        && p.curved_warm.iter().zip(&warm).all(|(x, y)| x.0 == y.0 && x.1 == y.1 && x.2 == y.2 && bits(&x.3, &y.3))
                })
            });
            if !unchanged {
                same[key.0] = false;
                same[key.1] = false;
            }
        }
        // By lowest body: whether all of a group are quiet, and whether they passed the comparison.
        let (mut still, mut passed) = (vec![true; n], vec![true; n]);
        for b in 1..n {
            let r = find(&mut root, b);
            still[r] &= quiet[b];
            passed[r] &= self.trial[b] && same[b];
        }
        let mut let_out = false;
        for b in 1..n {
            let r = find(&mut root, b);
            if self.out[b] != 0 {
                continue;
            }
            if still[r] && passed[r] {
                self.out[b] = r + 1;
                let_out = true;
            } else if still[r] && !self.trial[b] {
                if self.wait[b].0 == 0 {
                    self.trial[b] = true;
                } else {
                    self.wait[b].0 -= 1;
                }
                continue;
            } else if self.trial[b] {
                let next = (2 * self.wait[b].1).clamp(1, LONGEST_WAIT);
                self.wait[b] = (next, next);
            }
            self.trial[b] = false;
        }
        // Members of a group try together.
        for b in 1..n {
            let r = find(&mut root, b);
            passed[r] = true;
        }
        for b in 1..n {
            let r = find(&mut root, b);
            passed[r] &= self.trial[b];
        }
        for b in 1..n {
            let r = find(&mut root, b);
            self.trial[b] &= passed[r];
        }
        if let_out {
            self.poses = poses.to_vec();
            if self.ledger {
                let own = crate::impulse_ledger::rows_of(|r| r.b.body_id.is_some_and(|b| b != 0 && self.out[b] != 0));
                self.held = Arc::new(self.held.iter().cloned().chain(own).collect());
            }
        }
    }

    /// Bodies the arm must keep clear of, or the tick has to be done again with everything.
    pub fn arm_touches(&mut self, touched: &[bool]) {
        self.reached |= touched.iter().zip(&self.out).any(|(&t, &g)| t && g != 0);
    }
}

/// Whether the arm can come within reach of a body in one tick.
pub(crate) fn near_arm<'a>(robot: &arm::coupled::Robot, geometry: &'a Geometry, poses: &'a [Isometry3<f64>], dt: f64) -> impl Fn(usize) -> bool + 'a {
    let boxes = robot.reach(ARM_REACH, dt);
    move |b| {
        let bounds = geometry.shape(b).compute_aabb(&poses[b].cast());
        boxes.iter().any(|x| x.intersects(&bounds))
    }
}
