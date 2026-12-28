//! RFold: ideas for running big models on few GPUs ("folding"), pure Rust, no dependencies.
//! 折りたたみ: 少ないGPUで大きなモデルを動かすための計算と計画。
//! mla = KV cache folded into a latent vector; quant = weights folded into few bits;
//! moe = experts folded out to host RAM; sbm / tiers = which part sits where (simulated bifurcation).
//! All numbers are formula-based estimates, not measurements.
pub mod bifurcation;
pub mod fold;
pub mod mla;
pub mod modelindex;
pub mod moe;
pub mod plugin;
pub mod quant;
pub mod sbm;
