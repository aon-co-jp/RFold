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

/// Working MLA key/value compression (arXiv 2405.04434, section 2.1) without the rotary part.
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
        let scale = 1.0 / (self.d_head as f64).sqrt();
        let scores: Vec<f64> = cache.iter().map(|c| c.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() * scale).collect();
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
}
