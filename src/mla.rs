//! KV cache size: standard multi-head attention vs. DeepSeek's Multi-head Latent Attention (MLA).
//! MLA stores one small latent vector (+ a small rotary part) per token and layer instead of full K and V.
//! Formulas only (arXiv 2405.04434 describes MLA); nothing here is measured.

/// Bytes per token for ordinary attention: layers * heads * (k_dim + v_dim) * bytes.
pub fn kv_bytes_per_token_mha(layers: u64, heads: u64, k_dim: u64, v_dim: u64, bytes: f64) -> f64 {
    (layers * heads * (k_dim + v_dim)) as f64 * bytes
}

/// Bytes per token for MLA: layers * (kv_lora_rank + rope_dim) * bytes.
pub fn kv_bytes_per_token_mla(layers: u64, kv_lora_rank: u64, rope_dim: u64, bytes: f64) -> f64 {
    (layers * (kv_lora_rank + rope_dim)) as f64 * bytes
}

/// Longest context (tokens) that fits a byte budget.
pub fn max_context(budget_bytes: f64, per_token: f64) -> u64 {
    if per_token <= 0.0 { 0 } else { (budget_bytes / per_token).floor() as u64 }
}

/// How many times smaller `folded` is than `plain`.
pub fn shrink_factor(plain: f64, folded: f64) -> f64 {
    if folded <= 0.0 { 0.0 } else { plain / folded }
}

/// Config values published for DeepSeek-V3 (61 layers, 128 heads, qk 128+64, v 128, rank 512, rope 64).
pub const DEEPSEEK_V3: (u64, u64, u64, u64, u64, u64) = (61, 128, 192, 128, 512, 64);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mla_is_much_smaller_than_mha_for_v3_shape() {
        let (l, h, k, v, r, p) = DEEPSEEK_V3;
        let mha = kv_bytes_per_token_mha(l, h, k, v, 2.0);
        let mla = kv_bytes_per_token_mla(l, r, p, 2.0);
        assert_eq!(mla, 61.0 * 576.0 * 2.0);
        assert!(shrink_factor(mha, mla) > 50.0);
    }
    #[test]
    fn context_from_budget() {
        assert_eq!(max_context(1000.0, 10.0), 100);
        assert_eq!(max_context(1000.0, 0.0), 0);
    }
}

/// Working MLA key/value compression (arXiv 2405.04434, section 2.1) with decoupled rotary keys (`attend_rope`).
/// Matrices are row major. The cache keeps only the latent vector of each token.
/// The weights must come from a model trained for MLA; this does not convert other models.
pub struct Mla {
    d_model: usize,
    heads: usize,
    d_head: usize,
    latent: usize,
    w_dkv: Vec<f64>, // latent x d_model
    w_uk: Vec<f64>,  // (heads * d_head) x latent
    w_uv: Vec<f64>,  // (heads * d_head) x latent
}

fn matvec(m: &[f64], cols: usize, v: &[f64]) -> Vec<f64> {
    m.chunks(cols).map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum()).collect()
}

impl Mla {
    pub fn new(d_model: usize, heads: usize, d_head: usize, latent: usize, w_dkv: Vec<f64>, w_uk: Vec<f64>, w_uv: Vec<f64>) -> Result<Mla, String> {
        let up = heads * d_head * latent;
        if d_model == 0 || heads == 0 || d_head == 0 || latent == 0 {
            return Err("sizes must not be zero".into());
        }
        if w_dkv.len() != latent * d_model || w_uk.len() != up || w_uv.len() != up {
            return Err("matrix sizes do not match".into());
        }
        Ok(Mla { d_model, heads, d_head, latent, w_dkv, w_uk, w_uv })
    }

    /// What is cached for one token.
    pub fn compress(&self, hidden: &[f64]) -> Vec<f64> {
        assert_eq!(hidden.len(), self.d_model);
        matvec(&self.w_dkv, self.d_model, hidden)
    }

    /// Attention of one head over the cached latents. The key projection is absorbed into the
    /// query, so full keys are never rebuilt; only the weighted latent is projected to a value.
    pub fn attend(&self, head: usize, query: &[f64], cache: &[Vec<f64>]) -> Vec<f64> {
        self.weighted(head, query, cache, &[], self.d_head)
    }

    fn weighted(&self, head: usize, query: &[f64], cache: &[Vec<f64>], extra: &[f64], key_dim: usize) -> Vec<f64> {
        assert!(head < self.heads && query.len() == self.d_head && !cache.is_empty());
        let block = self.d_head * self.latent;
        let uk = &self.w_uk[head * block..(head + 1) * block];
        let uv = &self.w_uv[head * block..(head + 1) * block];
        let mut q = vec![0.0; self.latent];
        for (row, qi) in uk.chunks(self.latent).zip(query) {
            for (out, w) in q.iter_mut().zip(row) {
                *out += w * qi;
            }
        }
        let scale = 1.0 / (key_dim as f64).sqrt();
        let scores: Vec<f64> = cache
            .iter()
            .enumerate()
            .map(|(t, c)| (c.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() + extra.get(t).copied().unwrap_or(0.0)) * scale)
            .collect();
        let max = scores.iter().fold(f64::NEG_INFINITY, |m, s| m.max(*s));
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let total: f64 = weights.iter().sum();
        let mut mixed = vec![0.0; self.latent];
        for (w, c) in weights.iter().zip(cache) {
            for (out, v) in mixed.iter_mut().zip(c) {
                *out += w / total * v;
            }
        }
        matvec(uv, self.latent, &mixed)
    }
}

/// Rotary embedding in the "rotate half" layout used by DeepSeek's published models.
pub fn rope(v: &mut [f64], position: usize, base: f64) {
    let half = v.len() / 2;
    for i in 0..half {
        let angle = position as f64 / base.powf(2.0 * i as f64 / v.len() as f64);
        let (sin, cos) = angle.sin_cos();
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * cos - b * sin;
        v[i + half] = b * cos + a * sin;
    }
}

/// Decoupled RoPE (DeepSeek-V2): one short rotary key shared by all heads is cached next to the latent.
pub struct RopeHead {
    d_rope: usize,
    base: f64,
    w_kr: Vec<f64>, // d_rope x d_model
}

impl RopeHead {
    pub fn new(d_model: usize, d_rope: usize, base: f64, w_kr: Vec<f64>) -> Result<RopeHead, String> {
        if d_rope == 0 || d_rope % 2 != 0 || w_kr.len() != d_rope * d_model || base <= 1.0 {
            return Err("d_rope must be even and match the matrix; base above 1".into());
        }
        Ok(RopeHead { d_rope, base, w_kr })
    }
}

/// Key/value cache: latent vector and rotated rotary key per token.
#[derive(Default)]
pub struct Cache {
    latent: Vec<Vec<f64>>,
    keys: Vec<Vec<f64>>,
}

impl Cache {
    pub fn len(&self) -> usize {
        self.latent.len()
    }
    pub fn is_empty(&self) -> bool {
        self.latent.is_empty()
    }
}

impl Mla {
    /// Adds the next token. Its position is the cache length.
    pub fn push(&self, rope_head: &RopeHead, cache: &mut Cache, hidden: &[f64]) {
        let mut k = matvec(&rope_head.w_kr, self.d_model, hidden);
        rope(&mut k, cache.len(), rope_head.base);
        cache.latent.push(self.compress(hidden));
        cache.keys.push(k);
    }

    /// Attention of one head for the token at the last cached position, with rotary positions.
    /// `q_content` has d_head values, `q_rope` has d_rope values (before rotation).
    pub fn attend_rope(&self, rope_head: &RopeHead, head: usize, q_content: &[f64], q_rope: &[f64], cache: &Cache) -> Vec<f64> {
        assert!(!cache.is_empty() && q_rope.len() == rope_head.d_rope);
        let mut qr = q_rope.to_vec();
        rope(&mut qr, cache.len() - 1, rope_head.base);
        let extra: Vec<f64> = cache.keys.iter().map(|k| k.iter().zip(&qr).map(|(a, b)| a * b).sum()).collect();
        self.weighted(head, q_content, &cache.latent, &extra, self.d_head + rope_head.d_rope)
    }
}

#[cfg(test)]
mod attention_tests {
    use super::*;

    #[test]
    fn absorbed_attention_equals_rebuilding_keys_and_values() {
        let (d, h, dh, l) = (6, 2, 3, 2);
        let fill = |n: usize, k: f64| (0..n).map(|i| ((i as f64 + 1.0) * k).sin()).collect::<Vec<f64>>();
        let m = Mla::new(d, h, dh, l, fill(l * d, 0.7), fill(h * dh * l, 1.3), fill(h * dh * l, 2.1)).unwrap();
        let cache: Vec<Vec<f64>> = (0..5).map(|t| m.compress(&fill(d, 0.3 + t as f64))).collect();
        let q = fill(dh, 0.9);
        let head = 1;
        let block = head * dh * l..(head + 1) * dh * l;
        let keys: Vec<Vec<f64>> = cache.iter().map(|c| matvec(&m.w_uk[block.clone()], l, c)).collect();
        let values: Vec<Vec<f64>> = cache.iter().map(|c| matvec(&m.w_uv[block.clone()], l, c)).collect();
        let e: Vec<f64> = keys.iter().map(|k| (k.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() / (dh as f64).sqrt()).exp()).collect();
        let sum: f64 = e.iter().sum();
        let got = m.attend(head, &q, &cache);
        for i in 0..dh {
            let full: f64 = values.iter().zip(&e).map(|(v, w)| w / sum * v[i]).sum();
            assert!((full - got[i]).abs() < 1e-12);
        }
        assert!(Mla::new(d, h, dh, l, vec![], vec![], vec![]).is_err());
    }

    #[test]
    fn rope_keeps_length_and_depends_only_on_distance() {
        let q = [0.3, -1.0, 2.0, 0.7];
        let k = [1.0, 0.5, -0.2, 0.9];
        let dot = |a: usize, b: usize| {
            let (mut x, mut y) = (q, k);
            rope(&mut x, a, 10000.0);
            rope(&mut y, b, 10000.0);
            x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>()
        };
        assert!((dot(5, 3) - dot(102, 100)).abs() < 1e-9);
        let mut v = q;
        rope(&mut v, 77, 10000.0);
        assert!((v.iter().map(|x| x * x).sum::<f64>() - q.iter().map(|x| x * x).sum::<f64>()).abs() < 1e-9);
    }

    #[test]
    fn rope_attention_matches_the_full_computation() {
        let (d, l, dh, dr) = (5, 2, 3, 4);
        let fill = |n: usize, k: f64| (0..n).map(|i| ((i as f64 + 1.0) * k).sin()).collect::<Vec<f64>>();
        let m = Mla::new(d, 1, dh, l, fill(l * d, 0.7), fill(dh * l, 1.3), fill(dh * l, 2.1)).unwrap();
        let r = RopeHead::new(d, dr, 10000.0, fill(dr * d, 0.4)).unwrap();
        let mut cache = Cache::default();
        for t in 0..4 {
            m.push(&r, &mut cache, &fill(d, 0.3 + t as f64));
        }
        let (qc, qr) = (fill(dh, 0.9), fill(dr, 1.7));
        let mut rq = qr.clone();
        rope(&mut rq, 3, 10000.0);
        let mut e = Vec::new();
        for t in 0..4 {
            let key = matvec(&m.w_uk, l, &cache.latent[t]);
            let mut kr = matvec(&r.w_kr, d, &fill(d, 0.3 + t as f64));
            rope(&mut kr, t, 10000.0);
            let s: f64 = key.iter().zip(&qc).chain(kr.iter().zip(&rq)).map(|(a, b)| a * b).sum();
            e.push((s / ((dh + dr) as f64).sqrt()).exp());
        }
        let got = m.attend_rope(&r, 0, &qc, &qr, &cache);
        for i in 0..dh {
            let full: f64 = (0..4).map(|t| e[t] / e.iter().sum::<f64>() * matvec(&m.w_uv, l, &cache.latent[t])[i]).sum();
            assert!((full - got[i]).abs() < 1e-12);
        }
        assert!(RopeHead::new(d, 3, 10000.0, fill(3 * d, 1.0)).is_err());
    }
}
