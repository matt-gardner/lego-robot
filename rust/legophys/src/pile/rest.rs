//! Reuse of the solve for groups at rest (opt-in, LEGOPHYS_REST_REUSE=1, arm worlds).
//!
//! A resting pile poses the same contact problem every substep: same contacts, same velocities before the solve
//! (one substep of gravity), same answer (nothing moves). Pieces joined by contacts form a group. When a group enters
//! a substep as it entered an earlier one whose answer was "at rest", that answer is taken over (velocities, contact
//! impulses, warm start) and the group's contacts are left out of the solve.
//!
//! Nothing is held: contacts are still detected every tick, and a change of the contact set, of a contact beyond
//! detection noise, of a neighbour or of a velocity makes the whole group solve again in the same substep. Groups the
//! arm touches always solve.
//!
//! Every world has its own memory, so what else ran in the process never changes a result. Snapshots carry it, so a
//! restored world continues bit for bit.
use crate::{Body, Contact, V};
use std::{
    cell::RefCell,
    collections::{BTreeSet, HashMap},
};


/// Slower than this (mm/s, rad/s) counts as at rest: 0.0002 mm over a 20 s recording.
const REST: (f64, f64) = (1e-5, 1e-6);
/// Largest change of a contact point (mm), normal, and closing speed allowed by the gap (mm/s) still called the same.
/// Contact detection repeats itself only roughly on a pile that does not move (its search starts from the last tick's
/// result), so a rounding-level bound would never hold. Always measured from the remembered state, so changes do not
/// add up: a group at rest is held wrongly only if it was within about 0.1 % of slipping.
const SAME: (f64, f64, f64) = (1e-3, 1e-3, 1.);

/// Answers kept per group: contact detection can alternate between a few contact sets on a pile that does not move.
const KEEP: usize = 4;

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
struct Row {
    pair: [usize; 2],
    arms: [V; 2],
    normal: V,
    friction: f64,
    bias: f64,
    impulse: V,
    warm: Option<V>,
}

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
struct Group {
    bodies: Vec<usize>,
    inverse_mass: Vec<f64>,
    start: Vec<(V, V)>,
    end: Vec<(V, V)>,
    rows: Vec<Row>,
    /// Rolling-resistance couples of the solve, for the impulse ledger.
    couples: Vec<Couple>,
}

/// (pair, normal, angular impulse), as `rolling::ledger_couples` reports it.
pub(crate) type Couple = ([usize; 2], V, V);

/// What is left to solve this substep.
pub(crate) struct Plan {
    /// Contacts of the groups that must be solved, in order.
    pub open: Vec<usize>,
    /// Whether the arm touches any piece.
    pub arm: bool,
    /// Rolling-resistance couples of the reused groups.
    pub couples: Vec<Couple>,
    /// Those groups: bodies, contacts, velocities before the solve.
    groups: Vec<(Vec<usize>, Vec<usize>, Vec<(V, V)>)>,
}

/// What one world remembers.
#[derive(Default)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Memory {
    /// By lowest body index of the group, latest last.
    groups: HashMap<usize, Vec<Group>>,
    /// Groups reused and groups solved since the world was built.
    pub counts: (u64, u64),
    /// Contacts of unmoved pairs (still.rs).
    pairs: super::still::Pairs,
    /// Pairs being pushed apart since they overlapped by more than LEGOPHYS_PROJ_SAFETY_UM.
    pub deep: BTreeSet<(usize, usize)>,
    /// Groups left out because nothing changes in them (sleep.rs). A restored world finds them again.
    #[cfg_attr(feature = "python", serde(skip))]
    pub sleep: super::sleep::Sleep,
    /// Ticks for which the arm still counts as pressing on a large group (direct.rs). Changes results, so snapshots
    /// carry it, in a trailer of its own.
    #[cfg_attr(feature = "python", serde(skip))]
    pub pressing: u32,
    /// Of the real-time step: its contact finder and last impulses. Not in snapshots yet: a restored world starts cold.
    #[cfg_attr(feature = "python", serde(skip))]
    pub realtime: super::realtime::Memory,
}

impl Memory {
    /// Whether there is anything a snapshot must carry.
    #[cfg(feature = "python")]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty() && self.pairs.is_empty() && self.deep.is_empty()
    }

    /// Forget what was found and solved, e.g. when the table changes; pairs being pushed apart stay so.
    #[cfg(feature = "python")]
    pub fn forget(&mut self) {
        *self = Self { deep: std::mem::take(&mut self.deep), ..Self::default() };
    }
}

/// The deep pairs of the world being stepped.
pub(crate) fn with_deep<R>(f: impl FnOnce(&mut BTreeSet<(usize, usize)>) -> R) -> R {
    MEMORY.with(|m| f(&mut m.borrow_mut().deep))
}

/// The groups left out of the world being stepped.
pub(crate) fn with_sleep<R>(f: impl FnOnce(&mut super::sleep::Sleep) -> R) -> R {
    MEMORY.with(|m| f(&mut m.borrow_mut().sleep))
}

/// Whether the arm is pressing on a large group; `f` may change for how many ticks.
pub(crate) fn with_pressing<R>(f: impl FnOnce(&mut u32) -> R) -> R {
    MEMORY.with(|m| f(&mut m.borrow_mut().pressing))
}

/// What the real-time step keeps from tick to tick.
pub(crate) fn with_realtime<R>(f: impl FnOnce(&mut super::realtime::Memory) -> R) -> R {
    MEMORY.with(|m| f(&mut m.borrow_mut().realtime))
}

/// Whether a group that is reused stands still, instead of moving at a speed below the limit.
pub(crate) fn stands_still() -> bool {
    raised().is_some()
}

thread_local! {
    /// The memory of the world being stepped on this thread.
    static MEMORY: RefCell<Memory> = RefCell::default();
}

pub(crate) fn on() -> bool {
    crate::env_flag!("LEGOPHYS_REST_REUSE")
}

/// Hand a world's memory to the solver for the coming steps, replacing whatever a panicked step left behind.
pub(crate) fn lend(memory: &mut Memory) {
    MEMORY.with(|m| m.replace(std::mem::take(memory)));
}

/// Take it back after the steps.
pub(crate) fn reclaim() -> Memory {
    MEMORY.with(|m| m.take())
}

fn near(a: &(V, V), b: &(V, V)) -> bool {
    let limit = limit();
    (a.0 - b.0).amax() <= limit.0 && (a.1 - b.1).amax() <= limit.1
}

pub(crate) fn take_pairs() -> super::still::Pairs {
    MEMORY.with(|m| std::mem::take(&mut m.borrow_mut().pairs))
}

pub(crate) fn put_pairs(pairs: super::still::Pairs) {
    MEMORY.with(|m| m.borrow_mut().pairs = pairs);
}

/// LEGOPHYS_REST_LIMIT=v: groups in which nothing is faster than v mm/s (and v / 10 rad/s) after the solve count as at
/// rest and stand still while they are reused. Loaded piles can creep at a constant 0.0003 mm/s, which is the solver's
/// error, not sliding: a piece whose support falls short by one part in 5000 at v = 0.001 is faster after one substep.
fn limit() -> (f64, f64) {
    static L: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    *L.get_or_init(|| raised().map_or(REST, |v| (v, 0.1 * v)))
}

fn raised() -> Option<f64> {
    static V: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LEGOPHYS_REST_LIMIT").ok().and_then(|s| s.parse().ok()).filter(|v| *v > REST.0))
}

/// Take over the remembered answers; `touched` marks bodies with arm contacts.
pub(crate) fn enter(bodies: &mut [Body], contacts: &mut [Contact], touched: &[bool]) -> Plan {
    let n = bodies.len();
    let moves: Vec<bool> = bodies.iter().map(|b| b.inverse_mass > 0.).collect();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for c in contacts.iter() {
        let [a, b] = c.pair;
        if moves[a] && moves[b] {
            // The lower index stays the root, so a group is named by its lowest body.
            let (x, y) = (find(&mut parent, a), find(&mut parent, b));
            parent[x.max(y)] = x.min(y);
        }
    }
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut arm = vec![false; n];
    for i in (0..n).filter(|&i| moves[i]) {
        let r = find(&mut parent, i);
        members[r].push(i);
        arm[r] |= touched.get(i).copied().unwrap_or(false);
    }
    let mut stray = Vec::new();
    for (ci, c) in contacts.iter().enumerate() {
        match c.pair.iter().find(|&&i| moves[i]) {
            Some(&i) => rows[find(&mut parent, i)].push(ci),
            None => stray.push(ci),
        }
    }
    let mut plan = Plan { open: stray, arm: touched.iter().any(|t| *t), couples: Vec::new(), groups: Vec::new() };
    MEMORY.with(|memory| {
        let mut memory = memory.borrow_mut();
        let Memory { groups: memory, counts: (reused, solved), sleep, .. } = &mut *memory;
        for r in 0..n {
            if rows[r].is_empty() {
                match sleep.out.get(r) {
                    // Left out: its answer is reused without looking.
                    Some(&g) if g != 0 => *reused += u64::from(g == r + 1),
                    _ => {
                        memory.remove(&r);
                    }
                }
                continue;
            }
            let start: Vec<(V, V)> = members[r].iter().map(|&i| (bodies[i].velocity, bodies[i].spin)).collect();
            let known = memory.get(&r).into_iter().flatten().find(|g| {
                !arm[r]
                    && g.bodies == members[r]
                    && g.rows.len() == rows[r].len()
                    && g.start.iter().zip(&start).all(|(a, b)| near(a, b))
                    && g.inverse_mass.iter().zip(&members[r]).all(|(m, &i)| *m == bodies[i].inverse_mass)
                    && g.rows.iter().zip(&rows[r]).all(|(k, &ci)| {
                        let c = &contacts[ci];
                        k.pair == c.pair
                            && k.friction == c.friction
                            && (k.bias > 0.) == (c.bias > 0.)
                            && (k.bias - c.bias).abs() <= SAME.2
                            && (k.arms[0] - c.arms[0]).amax() <= SAME.0
                            && (k.arms[1] - c.arms[1]).amax() <= SAME.0
                            && (k.normal - c.normal).amax() <= SAME.1
                    })
            });
            if let Some(g) = known {
                for (&i, end) in g.bodies.iter().zip(&g.end) {
                    bodies[i].velocity = end.0;
                    bodies[i].spin = end.1;
                }
                for (k, &ci) in g.rows.iter().zip(&rows[r]) {
                    contacts[ci].impulse = k.impulse;
                    contacts[ci].warm = k.warm;
                }
                plan.couples.extend(&g.couples);
                *reused += 1;
            } else {
                if std::env::var_os("LEGOPHYS_DIAG_REST").is_some() {
                    eprintln!("RESTSOLVE group {r} bodies {} rows {} arm {} fastest {:.2e} mm/s", members[r].len(), rows[r].len(), arm[r], start.iter().map(|s| s.0.xy().amax()).fold(0f64, f64::max));
                    for g in memory.get(&r).into_iter().flatten() {
                        let v = g.start.iter().zip(&start).fold((0f64, 0f64), |m, (a, b)| (m.0.max((a.0 - b.0).amax()), m.1.max((a.1 - b.1).amax())));
                        let other = g.rows.iter().zip(&rows[r]).position(|(k, &ci)| k.pair != contacts[ci].pair);
                        let far = g.rows.iter().zip(&rows[r]).fold((0f64, 0f64, 0f64), |m, (k, &ci)| {
                            let c = &contacts[ci];
                            (m.0.max((k.arms[0] - c.arms[0]).amax()), m.1.max((k.normal - c.normal).amax()), m.2.max((k.bias - c.bias).abs()))
                        });
                        eprintln!("   remembered {} rows: start differs {v:?}, first other pair {other:?}, contact point/normal/gap speed differ {far:?}", g.rows.len());
                    }
                }
                *solved += 1;
                for &i in &members[r] {
                    if let Some(s) = sleep.solved.get_mut(i) {
                        *s = true;
                    }
                }
                plan.open.extend(&rows[r]);
                if !arm[r] {
                    plan.groups.push((std::mem::take(&mut members[r]), std::mem::take(&mut rows[r]), start));
                }
            }
        }
    });
    plan.open.sort_unstable();
    plan
}

/// Remember the solved groups that came out at rest; `couples` are the rolling couples of the solve.
pub(crate) fn leave(plan: Plan, bodies: &[Body], contacts: &[Contact], couples: &[Couple]) {
    MEMORY.with(|memory| {
        let mut memory = memory.borrow_mut();
        for (members, rows, start) in plan.groups {
            let end: Vec<(V, V)> = members.iter().map(|&i| (bodies[i].velocity, bodies[i].spin)).collect();
            if !end.iter().all(|e| near(e, &(V::zeros(), V::zeros()))) {
                continue;
            }
            let end = if raised().is_some() { vec![(V::zeros(), V::zeros()); end.len()] } else { end };
            let rows = rows
                .iter()
                .map(|&ci| {
                    let c = &contacts[ci];
                    Row { pair: c.pair, arms: c.arms, normal: c.normal, friction: c.friction, bias: c.bias, impulse: c.impulse, warm: c.warm }
                })
                .collect();
            let inverse_mass = members.iter().map(|&i| bodies[i].inverse_mass).collect();
            let couples = couples.iter().filter(|c| c.0.iter().any(|i| members.binary_search(i).is_ok())).copied().collect();
            let groups = memory.groups.entry(members[0]).or_default();
            if groups.len() == KEEP {
                groups.remove(0);
            }
            groups.push(Group { bodies: members, inverse_mass, start, end, rows, couples });
        }
    });
}
