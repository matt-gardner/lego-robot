//! Sparse symmetric positive definite systems in blocks of six, one block row per body and one for the arm's joints:
//! order of elimination, Cholesky factor and solution.
pub type Six = [[f64; 6]; 6];
/// No node: this side of a contact does not move.
pub const FIXED: usize = usize::MAX;

/// Order of elimination and fill for a set of nodes joined in pairs; the last node (the arm) stays last.
pub struct Symbolic {
    place: Vec<usize>,
    /// Per column: start of its blocks; the first is the diagonal.
    start: Vec<usize>,
    rows: Vec<u32>,
    /// Per column and pair of its blocks below the diagonal: where the product goes.
    target: Vec<u32>,
    target_start: Vec<usize>,
}

impl Symbolic {
    pub fn new(n: usize, joined: &[(usize, usize)]) -> Symbolic {
        let words = n.div_ceil(64);
        let mut near = vec![vec![0u64; words]; n];
        for &(a, b) in joined {
            near[a][b / 64] |= 1 << (b % 64);
            near[b][a / 64] |= 1 << (a % 64);
        }
        let mut place = vec![usize::MAX; n];
        let mut columns: Vec<Vec<usize>> = Vec::with_capacity(n);
        for k in 0..n {
            // Fewest neighbours first.
            let next = (0..n)
                .filter(|&i| place[i] == usize::MAX && (i + 1 < n || k + 1 == n))
                .min_by_key(|&i| near[i].iter().map(|w| w.count_ones()).sum::<u32>())
                .unwrap();
            place[next] = k;
            let mine = std::mem::replace(&mut near[next], vec![0; words]);
            let around: Vec<usize> = (0..n).filter(|&i| mine[i / 64] >> (i % 64) & 1 == 1).collect();
            for &i in &around {
                for (w, m) in near[i].iter_mut().zip(&mine) {
                    *w |= m;
                }
                near[i][i / 64] &= !(1 << (i % 64));
                near[i][next / 64] &= !(1 << (next % 64));
            }
            columns.push(around);
        }
        let (mut start, mut rows) = (vec![0], Vec::new());
        for (k, c) in columns.iter().enumerate() {
            let mut c: Vec<u32> = c.iter().map(|&i| place[i] as u32).collect();
            c.sort_unstable();
            rows.push(k as u32);
            rows.extend(c);
            start.push(rows.len());
        }
        let mut s = Symbolic { place, start, rows, target: Vec::new(), target_start: vec![0] };
        for k in 0..n {
            let (first, end) = (s.start[k] + 1, s.start[k + 1]);
            for a in first..end {
                for b in a..end {
                    let t = s.find(s.rows[b] as usize, s.rows[a] as usize);
                    s.target.push(t as u32);
                }
            }
            s.target_start.push(s.target.len());
        }
        s
    }

    fn find(&self, row: usize, column: usize) -> usize {
        let r = self.start[column]..self.start[column + 1];
        r.start + self.rows[r].binary_search(&(row as u32)).unwrap()
    }

    pub fn blocks(&self) -> usize {
        self.rows.len()
    }

    /// Where the block of nodes a, b is kept, and whether it is kept as (b, a).
    pub fn at(&self, a: usize, b: usize) -> (usize, bool) {
        let (p, q) = (self.place[a], self.place[b]);
        if p >= q { (self.find(p, q), false) } else { (self.find(q, p), true) }
    }

    /// Cholesky factor in place, from the lower half; the diagonal of the factor is kept inverted.
    pub fn factor(&self, h: &mut [Six]) {
        for k in 0..self.start.len() - 1 {
            let (first, end) = (self.start[k], self.start[k + 1]);
            let l = cholesky(&mut h[first]);
            for b in &mut h[first + 1..end] {
                // b L^-T, row by row.
                for row in b.iter_mut() {
                    for j in 0..6 {
                        let mut x = row[j];
                        for m in 0..j {
                            x -= l[j][m] * row[m];
                        }
                        row[j] = x * l[j][j];
                    }
                }
            }
            let mut t = self.target_start[k];
            for a in first + 1..end {
                let turned: Six = std::array::from_fn(|i| std::array::from_fn(|j| h[a][j][i]));
                for b in a..end {
                    let left = h[b];
                    less_product(&mut h[self.target[t] as usize], &left, &turned);
                    t += 1;
                }
            }
        }
    }

    /// Position of a node in the order.
    pub fn place(&self, node: usize) -> usize {
        self.place[node]
    }

    pub fn solve(&self, h: &[Six], x: &mut [[f64; 6]]) {
        let n = self.start.len() - 1;
        for k in 0..n {
            let l = &h[self.start[k]];
            let mut y = x[k];
            for j in 0..6 {
                for m in 0..j {
                    y[j] -= l[j][m] * y[m];
                }
                y[j] *= l[j][j];
            }
            x[k] = y;
            for i in self.start[k] + 1..self.start[k + 1] {
                let to = &mut x[self.rows[i] as usize];
                for r in 0..6 {
                    to[r] -= dot6(&h[i][r], &y);
                }
            }
        }
        for k in (0..n).rev() {
            let mut y = x[k];
            for i in self.start[k] + 1..self.start[k + 1] {
                let from = &x[self.rows[i] as usize];
                for r in 0..6 {
                    for c in 0..6 {
                        y[c] = (-h[i][r][c]).mul_add(from[r], y[c]);
                    }
                }
            }
            let l = &h[self.start[k]];
            for j in (0..6).rev() {
                for m in j + 1..6 {
                    y[j] -= l[m][j] * y[m];
                }
                y[j] *= l[j][j];
            }
            x[k] = y;
        }
    }
}

fn cholesky(a: &mut Six) -> Six {
    for j in 0..6 {
        let mut d = a[j][j];
        for m in 0..j {
            d -= a[j][m] * a[j][m];
        }
        let inverse = 1. / d.max(1e-300).sqrt();
        a[j][j] = inverse;
        for i in j + 1..6 {
            let mut x = a[i][j];
            for m in 0..j {
                x -= a[i][m] * a[j][m];
            }
            a[i][j] = x * inverse;
        }
    }
    *a
}

/// c -= a b, with b given by rows.
#[inline(always)]
fn less_product(c: &mut Six, a: &Six, b: &Six) {
    for i in 0..6 {
        let mut row = c[i];
        for m in 0..6 {
            let x = -a[i][m];
            for j in 0..6 {
                row[j] = x.mul_add(b[m][j], row[j]);
            }
        }
        c[i] = row;
    }
}

#[inline(always)]
fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let even = a[4].mul_add(b[4], a[2].mul_add(b[2], a[0] * b[0]));
    let odd = a[5].mul_add(b[5], a[3].mul_add(b[3], a[1] * b[1]));
    even + odd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factorisation_solves_a_chain_and_a_ring() {
        for joined in [vec![(0, 1), (1, 2), (2, 3), (3, 4)], vec![(0, 1), (1, 2), (2, 3), (0, 3), (3, 4), (1, 4)]] {
            let s = Symbolic::new(5, &joined);
            let mut h = vec![[[0.; 6]; 6]; s.blocks()];
            let mut full = [[0.; 30]; 30];
            for a in 0..5 {
                for i in 0..6 {
                    h[s.at(a, a).0][i][i] = 9. + i as f64;
                    full[6 * a + i][6 * a + i] = 9. + i as f64;
                }
            }
            for &(a, b) in &joined {
                let (place, turned) = s.at(a, b);
                for i in 0..6 {
                    for j in 0..6 {
                        let x = ((i * 7 + j * 3 + a) % 5) as f64 * 0.1 - 0.2;
                        if turned { h[place][j][i] = x } else { h[place][i][j] = x }
                        full[6 * a + i][6 * b + j] = x;
                        full[6 * b + j][6 * a + i] = x;
                    }
                }
            }
            let want: Vec<[f64; 6]> = (0..5).map(|a| std::array::from_fn(|i| (a * 6 + i) as f64 - 11.)).collect();
            let mut x = vec![[0.; 6]; 5];
            for a in 0..5 {
                x[s.place[a]] = std::array::from_fn(|i| (0..30).map(|j| full[6 * a + i][j] * want[j / 6][j % 6]).sum());
            }
            s.factor(&mut h);
            s.solve(&h, &mut x);
            for a in 0..5 {
                (0..6).for_each(|i| assert!((x[s.place[a]][i] - want[a][i]).abs() < 1e-9));
            }
        }
    }
}
