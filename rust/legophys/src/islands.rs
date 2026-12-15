//! Contact islands for catalog piles (0.6.5 performance). Bodies are joined
//! by contacts between two dynamic bodies; body 0 (static table) never joins
//! islands. Returns contact indices per island, each in original order.
use super::Contact;

/// Rest speeds (scene mm/s, rad/s) and the consecutive ticks before sleeping.
pub(crate) const REST_SPEED: f64 = 0.1;
pub(crate) const REST_SPIN: f64 = 0.01;
pub(crate) const SLEEP_TICKS: u32 = 50;
/// A sleeping island is woken for re-validation after this many ticks asleep.
pub(crate) const REVALIDATE_TICKS: u32 = 500;

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

pub(crate) fn partition(bodies: usize, contacts: &[Contact], fixed: impl Fn(usize) -> bool) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..bodies).collect();
    for c in contacts {
        let [a, b] = c.pair;
        if !fixed(a) && !fixed(b) {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut index = vec![usize::MAX; bodies];
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (i, c) in contacts.iter().enumerate() {
        let body = if !fixed(c.pair[0]) { c.pair[0] } else { c.pair[1] };
        let root = find(&mut parent, body);
        if index[root] == usize::MAX {
            index[root] = out.len();
            out.push(Vec::new());
        }
        out[index[root]].push(i);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::V;
    fn c(a: usize, b: usize) -> Contact {
        Contact { pair: [a, b], arms: [V::zeros(); 2], normal: V::z(), friction: 0.5, impulse: V::zeros(), bias: 0. }
    }
    #[test]
    fn table_never_joins_islands_and_chains_do() {
        let contacts = [c(0, 1), c(0, 2), c(1, 3), c(3, 4), c(0, 4), c(2, 5)];
        assert_eq!(partition(6, &contacts, |i| i == 0), vec![vec![0, 2, 3, 4], vec![1, 5]]);
        // A sleeping (fixed) body 3 splits the chain.
        assert_eq!(partition(6, &contacts, |i| i == 0 || i == 3), vec![vec![0, 2], vec![1, 5], vec![3, 4]]);
    }
}
