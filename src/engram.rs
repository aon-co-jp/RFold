//! Conditional memory after DeepSeek Engram (arXiv 2601.07372), written from the paper's equations:
//! the last 2..=N token ids are hashed into tables (one per order and head), the rows are
//! concatenated, and a gate from the hidden state decides how much of them to use.
//! `conv_fuse` is the causal depthwise convolution; `Predictor` trains tables with SGD.
//! Not included: tokenizer normalisation, training inside a transformer. Not DeepSeek's code.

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

/// Conditional memory over the knowledge digest (`knowledge/digest.jsonl`): documents are
/// addressed by hashed character bigrams and trigrams, so it also works for Japanese.
#[derive(Default)]
pub struct Knowledge {
    lines: Vec<String>,
    index: std::collections::HashMap<u64, Vec<usize>>,
}

fn grams(text: &str) -> std::collections::HashSet<u64> {
    let chars: Vec<u32> = text.to_lowercase().chars().filter(|c| c.is_alphanumeric()).map(u32::from).collect();
    (2..=3u64).flat_map(|n| chars.windows(n as usize).map(move |w| hash(w, n))).collect()
}

impl Knowledge {
    /// One document per line; the whole line is indexed.
    pub fn from_lines(text: &str) -> Knowledge {
        let mut k = Knowledge::default();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            for g in grams(line) {
                k.index.entry(g).or_default().push(k.lines.len());
            }
            k.lines.push(line.to_string());
        }
        k
    }

    /// The best matching lines; rare grams count more.
    pub fn recall(&self, query: &str, limit: usize) -> Vec<&str> {
        let mut score = vec![0.0f64; self.lines.len()];
        for g in grams(query) {
            if let Some(docs) = self.index.get(&g) {
                let weight = (1.0 + self.lines.len() as f64 / docs.len() as f64).ln();
                for &d in docs {
                    score[d] += weight;
                }
            }
        }
        let mut order: Vec<usize> = (0..self.lines.len()).filter(|&d| score[d] > 0.0).collect();
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        order.into_iter().take(limit).map(|d| self.lines[d].as_str()).collect()
    }
}

/// Causal depthwise convolution over time followed by SiLU and a residual:
/// Y = SiLU(Conv(RMSNorm(V))) + V. `kernel[tap][channel]`, tap 0 is the current token.
pub fn conv_fuse(values: &[Vec<f32>], kernel: &[Vec<f32>], dilation: usize) -> Vec<Vec<f32>> {
    assert!(dilation > 0);
    let normed: Vec<Vec<f32>> = values.iter().map(|v| rms_norm(v)).collect();
    (0..values.len())
        .map(|t| {
            (0..values[t].len())
                .map(|c| {
                    let y: f32 = kernel
                        .iter()
                        .enumerate()
                        .filter_map(|(k, w)| t.checked_sub(k * dilation).map(|at| w[c] * normed[at][c]))
                        .sum();
                    values[t][c] + y / (1.0 + (-y).exp())
                })
                .collect()
        })
        .collect()
}

/// A next-token predictor made of the memory and one output layer, trained with plain SGD.
/// It shows that the tables learn from data; it is not a language model to chat with,
/// and the gate and convolution are not trained.
pub struct Predictor {
    pub memory: Engram,
    vocab: usize,
    out: Vec<f32>, // vocab x width
}

impl Predictor {
    pub fn new(memory: Engram, vocab: usize) -> Predictor {
        let out = vec![0.0; vocab * memory.width()];
        let mut p = Predictor { memory, vocab, out };
        // Small fixed pseudo-random rows, otherwise both sides stay zero and nothing learns.
        let mut state = 1u64;
        for table in &mut p.memory.tables {
            for x in table {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *x = (state >> 40) as f32 / (1u64 << 24) as f32 * 0.2 - 0.1;
            }
        }
        p
    }

    fn probabilities(&self, v: &[f32]) -> Vec<f32> {
        let logits: Vec<f32> = self.out.chunks(v.len()).map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum()).collect();
        let max = logits.iter().fold(f32::NEG_INFINITY, |m, x| m.max(*x));
        let exp: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
        let sum: f32 = exp.iter().sum();
        exp.iter().map(|x| x / sum).collect()
    }

    pub fn predict(&self, tokens: &[u32], at: usize) -> u32 {
        let p = self.probabilities(&self.memory.lookup(tokens, at));
        (0..self.vocab).fold(0, |best, i| if p[i] > p[best] { i } else { best }) as u32
    }

    /// One cross-entropy step on the token after `at`; returns the loss before the step.
    pub fn train(&mut self, tokens: &[u32], at: usize, next: u32, lr: f32) -> f32 {
        let v = self.memory.lookup(tokens, at);
        let p = self.probabilities(&v);
        let mut back = vec![0.0f32; v.len()];
        for (class, row) in self.out.chunks_mut(v.len()).enumerate() {
            let err = p[class] - if class == next as usize { 1.0 } else { 0.0 };
            for ((b, w), x) in back.iter_mut().zip(row).zip(&v) {
                *b += err * *w;
                *w -= lr * err * x;
            }
        }
        let dim = self.memory.dim;
        for (table, row) in self.memory.addresses(tokens, at) {
            let grad = &back[table * dim..(table + 1) * dim];
            for (x, g) in self.memory.row_mut(table, row).iter_mut().zip(grad) {
                *x -= lr * g;
            }
        }
        -p[next as usize].max(1e-9).ln()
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

    #[test]
    fn convolution_is_causal() {
        let kernel = vec![vec![1.0, 1.0]; 2];
        let a = conv_fuse(&[vec![1.0, 2.0], vec![3.0, 4.0]], &kernel, 1);
        let b = conv_fuse(&[vec![1.0, 2.0], vec![9.0, -4.0]], &kernel, 1);
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
    }

    #[test]
    fn predictor_learns_a_repeating_sequence() {
        let tokens: Vec<u32> = (0..60).map(|i| [1, 2, 3, 1, 4, 5][i % 6]).collect();
        let mut p = Predictor::new(Engram::new(3, 2, 8, 200).unwrap(), 6);
        for _ in 0..30 {
            for at in 2..tokens.len() - 1 {
                p.train(&tokens, at, tokens[at + 1], 0.2);
            }
        }
        assert!((2..tokens.len() - 1).all(|at| p.predict(&tokens, at) == tokens[at + 1]));
    }

    #[test]
    fn knowledge_is_recalled_in_japanese_and_english() {
        let k = Knowledge::from_lines("{\"text\":\"認可は拒否を既定にする\"}\n{\"text\":\"simulated bifurcation solves Ising\"}\n");
        assert!(k.recall("認可の既定", 1)[0].contains("認可"));
        assert!(k.recall("Bifurcation", 1)[0].contains("Ising"));
        assert!(k.recall("zzzz", 3).is_empty());
    }
}
