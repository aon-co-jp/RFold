//! Weight size after quantization. Bits-per-weight are approximate averages of common llama.cpp
//! formats (they vary by model); use for sizing, not for exact file sizes.

pub const FORMATS: &[(&str, f64)] = &[
    ("F16", 16.0), ("FP8", 8.0), ("Q8_0", 8.5), ("Q6_K", 6.56), ("Q5_K_M", 5.7),
    ("Q4_K_M", 4.85), ("Q3_K_M", 3.9), ("Q2_K", 2.63), ("IQ1_S", 1.56),
];

pub fn bits_per_weight(name: &str) -> Option<f64> {
    FORMATS.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|x| x.1)
}

/// Bytes for `params_b` billion parameters at the named format.
pub fn weight_bytes(params_b: f64, name: &str) -> Option<f64> {
    Some(params_b * 1e9 * bits_per_weight(name)? / 8.0)
}

/// Largest listed format (most bits) whose weights fit `budget` bytes.
pub fn best_format(params_b: f64, budget: f64) -> Option<&'static str> {
    FORMATS
        .iter()
        .filter(|(_, b)| params_b * 1e9 * b / 8.0 <= budget)
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .map(|x| x.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes() {
        assert_eq!(weight_bytes(8.0, "F16"), Some(16e9));
        assert!(weight_bytes(1.0, "nope").is_none());
    }
    #[test]
    fn picks_largest_that_fits() {
        // 70B in 50 GB: Q4_K_M = 42.4 GB fits, Q5_K_M = 49.9 GB fits too -> Q5_K_M; Q6_K 57 GB does not
        assert_eq!(best_format(70.0, 50e9), Some("Q5_K_M"));
        assert_eq!(best_format(70.0, 1e9), None);
    }
}
