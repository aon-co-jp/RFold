//! One report that combines everything: quantization, MLA KV folding, MoE expert offload, tiers.
use crate::{mla, moe, quant};

pub struct Input {
    pub params_b: f64,
    pub quant: String,
    pub vram_gib: f64,
    pub ram_gib: f64,
    pub layers: u64,
    pub moe_expert_fraction: f64, // share of weights that are routed experts (0 = dense model)
    pub ctx: u64,
    pub mla: Option<(u64, u64)>,              // (kv_lora_rank, rope_dim); None = use MHA numbers below
    pub mha: (u64, u64, u64),                 // (heads, k_dim, v_dim) used when mla is None
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

pub fn report(i: &Input) -> Result<String, String> {
    let w = quant::weight_bytes(i.params_b, &i.quant).ok_or_else(|| format!("unknown quant {}", i.quant))?;
    let kv_tok = match i.mla {
        Some((r, p)) => mla::kv_bytes_per_token_mla(i.layers, r, p, 2.0),
        None => mla::kv_bytes_per_token_mha(i.layers, i.mha.0, i.mha.1, i.mha.2, 2.0),
    };
    let kv = kv_tok * i.ctx as f64;
    let experts = w * i.moe_expert_fraction;
    let dense = w - experts;
    let embed = (w * 0.02).min(dense); // rough: embeddings ~2% of weights (assumption)
    let m = moe::MoeModel {
        layers: i.layers,
        dense_bytes_per_layer: (dense - embed) / i.layers as f64,
        expert_bytes_per_layer: experts / i.layers as f64,
        embed_bytes: embed,
    };
    let p = moe::plan_moe(m, kv, i.vram_gib * GIB, i.ram_gib * GIB, 1.0 * GIB);
    let mut s = String::new();
    s += &format!("weights {:.1} GiB ({} , {:.1}B params) / 重み {:.1} GiB\n", w / GIB, i.quant, i.params_b, w / GIB);
    s += &format!("KV cache {:.2} GiB for {} tokens ({}) / KVキャッシュ {:.2} GiB\n", kv / GIB, i.ctx, if i.mla.is_some() { "MLA folded" } else { "plain attention" }, kv / GIB);
    s += &format!("GPU: dense + {} expert layers = {:.1} GiB of {:.1} GiB / GPUに密な層と専門家{}層\n", p.expert_layers_on_gpu, p.vram_used / GIB, i.vram_gib, p.expert_layers_on_gpu);
    s += &format!("RAM: {} layers of experts + embedding = {:.1} GiB of {:.1} GiB (--n-cpu-moe {}) / 専門家{}層をRAMへ\n", p.n_cpu_moe, p.ram_used / GIB, i.ram_gib, p.n_cpu_moe, p.n_cpu_moe);
    if p.fits {
        s += "Fits (capacity only; speed not estimated). / 容量上は載ります(速度は未推定)。\n";
    } else {
        s += &format!("Does NOT fit: short by {:.1} GiB. Try a smaller quant, shorter context or more RAM/virtual memory. / あと {:.1} GiB 足りません。\n", p.missing / GIB, p.missing / GIB);
        if let Some(q) = quant::best_format(i.params_b, (i.vram_gib + i.ram_gib) * GIB * 0.9) {
            s += &format!("Largest listed quant that fits VRAM+RAM: {q} / 載る最大の量子化: {q}\n");
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn base() -> Input {
        Input { params_b: 671.0, quant: "Q2_K".into(), vram_gib: 24.0, ram_gib: 256.0, layers: 61, moe_expert_fraction: 0.95, ctx: 8192, mla: Some((512, 64)), mha: (128, 192, 128) }
    }
    #[test]
    fn big_moe_on_one_card_with_big_ram_fits_by_capacity() {
        let r = report(&base()).unwrap();
        assert!(r.contains("Fits"), "{r}");
        assert!(r.contains("MLA folded"));
    }
    #[test]
    fn small_ram_reports_shortage() {
        let mut i = base();
        i.ram_gib = 16.0;
        let r = report(&i).unwrap();
        assert!(r.contains("NOT fit"), "{r}");
    }
    #[test]
    fn unknown_quant_is_error() {
        let mut i = base();
        i.quant = "zzz".into();
        assert!(report(&i).is_err());
    }
}
