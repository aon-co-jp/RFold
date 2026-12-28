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
