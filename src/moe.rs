//! Mixture-of-Experts offload plan: attention/dense parts and the KV cache stay on the GPU, as many
//! experts' layers as fit join them, the other layers' experts sit in host RAM (llama.cpp calls the
//! count of CPU layers `--n-cpu-moe`). Embedding (lookup table) goes to RAM first (Engram idea).
//! Capacity arithmetic only; speed is NOT estimated (unmeasured).

#[derive(Clone, Copy, Debug)]
pub struct MoeModel {
    pub layers: u64,
    pub dense_bytes_per_layer: f64,  // attention + shared experts + norms
    pub expert_bytes_per_layer: f64, // routed experts of one layer
    pub embed_bytes: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoePlan {
    pub expert_layers_on_gpu: u64,
    pub n_cpu_moe: u64,
    pub vram_used: f64,
    pub ram_used: f64,
    pub fits: bool,
    pub missing: f64, // bytes still missing when !fits
}

pub fn plan_moe(m: MoeModel, kv_bytes: f64, vram: f64, ram: f64, reserve: f64) -> MoePlan {
    let fixed = m.dense_bytes_per_layer * m.layers as f64 + kv_bytes + reserve;
    let free = (vram - fixed).max(0.0);
    let k = if m.expert_bytes_per_layer <= 0.0 { m.layers } else { ((free / m.expert_bytes_per_layer).floor() as u64).min(m.layers) };
    let cpu = m.layers - k;
    let vram_used = fixed.min(vram) + k as f64 * m.expert_bytes_per_layer;
    let ram_used = cpu as f64 * m.expert_bytes_per_layer + m.embed_bytes;
    let dense_missing = (fixed - vram).max(0.0);
    let ram_missing = (ram_used - ram).max(0.0);
    MoePlan { expert_layers_on_gpu: k, n_cpu_moe: cpu, vram_used, ram_used, fits: dense_missing == 0.0 && ram_missing == 0.0, missing: dense_missing + ram_missing }
}

#[cfg(test)]
mod tests {
    use super::*;
    const G: f64 = 1e9;
    fn m() -> MoeModel {
        MoeModel { layers: 40, dense_bytes_per_layer: 0.5 * G, expert_bytes_per_layer: 2.0 * G, embed_bytes: 2.0 * G }
    }
    #[test]
    fn more_vram_moves_experts_onto_gpu() {
        let a = plan_moe(m(), 1.0 * G, 24.0 * G, 128.0 * G, 1.0 * G);
        let b = plan_moe(m(), 1.0 * G, 48.0 * G, 128.0 * G, 1.0 * G);
        assert!(b.expert_layers_on_gpu > a.expert_layers_on_gpu);
        assert_eq!(a.n_cpu_moe + a.expert_layers_on_gpu, 40);
        assert!(a.fits);
    }
    #[test]
    fn reports_what_is_missing() {
        let p = plan_moe(m(), 1.0 * G, 16.0 * G, 20.0 * G, 1.0 * G); // dense alone = 20 GB > 16
        assert!(!p.fits);
        assert!(p.missing > 0.0);
    }
    #[test]
    fn small_ram_does_not_fit() {
        let p = plan_moe(m(), 0.0, 22.0 * G, 10.0 * G, 0.0);
        assert!(!p.fits && p.ram_used > 10.0 * G);
    }
}
