//! Conditional memory after DeepSeek Engram (arXiv 2601.07372), written from the paper's equations:
//! the last 2..=N token ids are hashed into tables (one per order and head), the rows are
//! concatenated, and a gate from the hidden state decides how much of them to use.
//! Not included: tokenizer normalisation, the depthwise convolution, training. Not DeepSeek's code.

pub struct Engram {
    orders: Vec<usize>,
    heads: usize,
    dim: usize,
    slots: usize, // prime
    tables: Vec<Vec<f32>>,
}

fn is_prime(n: usize) -> bool {
    n >= 2 && (2..).take_while(|d| d * d <= n).all(|d| n % d != 0)
}

/// Multiplicative XOR hash of an n-gram; `salt` separates orders and heads.
fn hash(gram: &[u32], salt: u64) -> u64 {
    gram.iter().fold(0x9E37_79B9_7F4A_7C15 ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93), |h, t| {
        (h ^ u64::from(*t)).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23)
    })
}

fn rms_norm(v: &[f32]) -> Vec<f32> {
    let rms = (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    v.iter().map(|x| x / (rms + 1e-6)).collect()
}

/// alpha = sigmoid(RMSNorm(h) . RMSNorm(k) / sqrt(d)).
pub fn gate(hidden: &[f32], key: &[f32]) -> f32 {
    assert_eq!(hidden.len(), key.len());
    let dot: f32 = rms_norm(hidden).iter().zip(rms_norm(key)).map(|(a, b)| a * b).sum();
    1.0 / (1.0 + (-dot / (hidden.len().max(1) as f32).sqrt()).exp())
}

impl Engram {
    /// Tables for n-grams of 2..=max_order, `heads` hashes each, `dim` floats per row,
    /// at least `min_slots` rows (rounded up to a prime). Rows start at zero.
    pub fn new(max_order: usize, heads: usize, dim: usize, min_slots: usize) -> Result<Engram, String> {
        if !(2..=8).contains(&max_order) || heads == 0 || heads > 64 || dim == 0 || min_slots == 0 {
            return Err("order 2..=8, heads 1..=64, dim and slots above 0".into());
        }
        let slots = (min_slots.max(2)..).find(|n| is_prime(*n)).expect("a prime exists");
        let orders: Vec<usize> = (2..=max_order).collect();
        let len = slots.checked_mul(dim).ok_or("table too large")?;
        let tables = vec![vec![0.0; len]; orders.len() * heads];
        Ok(Engram { orders, heads, dim, slots, tables })
    }

    /// Length of the looked-up vector.
    pub fn width(&self) -> usize {
        self.orders.len() * self.heads * self.dim
    }

    /// (table, row) for every order that the context is long enough for. These are known before
    /// the model runs, so rows can be fetched from host memory or disk ahead of time.
    pub fn addresses(&self, tokens: &[u32], at: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (o, &n) in self.orders.iter().enumerate() {
            if at >= tokens.len() || at + 1 < n {
                continue;
            }
            for k in 0..self.heads {
                let table = o * self.heads + k;
                out.push((table, (hash(&tokens[at + 1 - n..=at], table as u64) % self.slots as u64) as usize));
            }
        }
        out
    }

    pub fn row_mut(&mut self, table: usize, row: usize) -> &mut [f32] {
        &mut self.tables[table][row * self.dim..(row + 1) * self.dim]
    }

    /// Concatenated rows for the token at `at`; parts without enough context stay zero.
    pub fn lookup(&self, tokens: &[u32], at: usize) -> Vec<f32> {
        let mut out = vec![0.0; self.width()];
        for (table, row) in self.addresses(tokens, at) {
            out[table * self.dim..(table + 1) * self.dim].copy_from_slice(&self.tables[table][row * self.dim..(row + 1) * self.dim]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_depends_only_on_the_suffix() {
        let e = Engram::new(3, 2, 4, 100).unwrap();
        assert_eq!(e.slots, 101);
        assert_eq!(e.addresses(&[9, 8, 1, 2, 3], 4), e.addresses(&[7, 1, 2, 3], 3));
        assert!(e.addresses(&[1], 0).is_empty());
        assert_eq!(e.addresses(&[1, 2], 1).len(), 2); // only the 2-gram
        assert!(Engram::new(1, 1, 1, 1).is_err());
    }

    #[test]
    fn stored_rows_come_back() {
        let mut e = Engram::new(2, 1, 2, 11).unwrap();
        let tokens = [5, 6];
        let (t, r) = e.addresses(&tokens, 1)[0];
        e.row_mut(t, r).copy_from_slice(&[1.5, -2.0]);
        assert_eq!(e.lookup(&tokens, 1), vec![1.5, -2.0]);
        assert_eq!(e.lookup(&tokens, 0), vec![0.0, 0.0]);
    }

    #[test]
    fn gate_is_higher_for_a_matching_key() {
        let h = [1.0, -1.0, 2.0, 0.5];
        let away = [-1.0, 1.0, -2.0, -0.5];
        assert!(gate(&h, &h) > 0.5 && gate(&h, &away) < 0.5);
    }
}
