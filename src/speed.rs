//! Upper-bound decode speed from memory bandwidth, and which experts to keep on the GPU.
//! 帯域から見た生成速度の上限と、GPUに置くエキスパートの選び方。
//! Estimates only: real engines are slower (compute, latency, transfer overhead).

/// One memory tier: bytes read from it for each generated token, and its bandwidth (bytes/s).
#[derive(Clone, Copy, Debug)]
pub struct Tier {
    pub bytes_per_token: f64,
    pub bandwidth: f64,
}

/// Tokens per second if only memory reads cost time and tiers are read one after another.
/// Returns 0 when a tier with data has no bandwidth.
pub fn tokens_per_second(tiers: &[Tier]) -> f64 {
    let secs: f64 = tiers.iter().filter(|t| t.bytes_per_token > 0.0).map(|t| t.bytes_per_token / t.bandwidth.max(0.0)).sum();
    if secs > 0.0 { 1.0 / secs } else { 0.0 }
}

/// Keep the most often used experts (same size each) in fast memory.
/// `counts[i]` = how often expert i was routed to. Returns (resident experts, hit rate 0..1).
/// With no history the hit rate is the fraction of experts that fit.
pub fn resident_experts(counts: &[u64], slots: usize) -> (Vec<usize>, f64) {
    let slots = slots.min(counts.len());
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
    order.truncate(slots);
    let total: u64 = counts.iter().sum();
    let hit = if total == 0 {
        if counts.is_empty() { 0.0 } else { slots as f64 / counts.len() as f64 }
    } else {
        order.iter().map(|&i| counts[i]).sum::<u64>() as f64 / total as f64
    };
    (order, hit)
}

/// KV bytes per token after keeping one entry per `tokens_per_entry` tokens (token-wise compression)
/// and storing values with `bits` instead of 16. Both cost accuracy unless the model was built for it.
pub fn compressed_kv_bytes(plain_f16_bytes: f64, tokens_per_entry: f64, bits: f64) -> f64 {
    plain_f16_bytes / tokens_per_entry.max(1.0) * bits.clamp(1.0, 16.0) / 16.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slowest_tier_dominates() {
        let fast = Tier { bytes_per_token: 1e9, bandwidth: 1e12 };
        let ssd = Tier { bytes_per_token: 1e9, bandwidth: 5e9 };
        assert!((tokens_per_second(&[fast]) - 1000.0).abs() < 1e-9);
        assert!(tokens_per_second(&[fast, ssd]) < 5.0);
        assert_eq!(tokens_per_second(&[Tier { bytes_per_token: 1.0, bandwidth: 0.0 }]), 0.0);
        assert_eq!(tokens_per_second(&[]), 0.0);
    }

    #[test]
    fn hot_experts_stay() {
        let (r, hit) = resident_experts(&[1, 50, 3, 46], 2);
        assert_eq!(r, vec![1, 3]);
        assert!((hit - 0.96).abs() < 1e-9);
        assert_eq!(resident_experts(&[0, 0, 0, 0], 1).1, 0.25);
    }

    #[test]
    fn kv_shrinks() {
        assert_eq!(compressed_kv_bytes(1600.0, 4.0, 4.0), 100.0);
    }
}
