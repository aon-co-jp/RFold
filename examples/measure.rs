//! Measurements: `cargo run --release --example measure -- <text files for Engram>`
use rfold::bifurcation::*;
use rfold::engram::{Engram, Predictor};

fn main() {
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    let mut s = 12345u64;
    let mut edges = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            edges.push((i, j, if s & 1 == 0 { 1.0 } else { -1.0 }));
        }
    }
    let mut triples = Vec::new();
    for &(i, j, w) in &edges {
        triples.push((i, j, -w));
        triples.push((j, i, -w));
    }
    let j = Csr::from_triples(n, &triples);
    let h = vec![0.0; n];
    let steps = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2000);
    let base = Params { steps, agents: 32, ..Params::default() };
    let cut = |spins: &[f64]| edges.iter().filter(|e| spins[e.0] != spins[e.1]).map(|e| e.2).sum::<f64>();
    let a = tune_generalized(&j, &h, base);
    println!("tuned A = {a}");
    for dt in [0.5] {
        for mode in [Mode::Ballistic, Mode::Discrete, Mode::Generalized(a)] {
            let (mut raw, mut polished) = (0.0, 0.0);
            let start = std::time::Instant::now();
            for seed in 0..5 {
                let (mut spins, _) = sample_ising(&j, &h, Params { mode, dt, seed: seed * 1000 + 7, ..base });
                raw += cut(&spins);
                polish(&j, &h, &mut spins);
                polished += cut(&spins);
            }
            println!("dt={dt} {mode:?}: {:.1} polished {:.1} ({:.1}s)", raw / 5.0, polished / 5.0, start.elapsed().as_secs_f64() / 5.0);
        }
    }

    let mut text = Vec::new();
    for f in std::env::args().skip(1) {
        text.extend(std::fs::read(f).unwrap_or_default());
    }
    if text.len() < 1000 {
        return;
    }
    let tokens: Vec<u32> = text.iter().map(|b| *b as u32).collect();
    let split = tokens.len() * 9 / 10;
    let mut p = Predictor::new(Engram::new(4, 2, 8, 20000).unwrap(), 256);
    for epoch in 1..=4 {
        for at in 3..split {
            p.train(&tokens, at, tokens[at + 1], 0.1);
        }
        let right = (split..tokens.len() - 1).filter(|&at| p.predict(&tokens, at) == tokens[at + 1]).count();
        println!("epoch {epoch}: next byte right on unseen text {:.1}%", 100.0 * right as f64 / (tokens.len() - 1 - split) as f64);
    }
    let common = (0..256).max_by_key(|b| tokens[..split].iter().filter(|t| **t == *b).count()).unwrap();
    let base = tokens[split..].iter().filter(|t| **t == common).count();
    println!("always the most common byte: {:.1}% ({} bytes of text)", 100.0 * base as f64 / (tokens.len() - split) as f64, tokens.len());
}
