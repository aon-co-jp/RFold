//! rfold CLI. `rfold plugin status|install|install-latest`, `rfold fit ...`, `rfold index FILE`.
use rfold::{fold, modelindex, plugin};
use std::io::Read;

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}
fn num(a: &[String], k: &str, d: f64) -> f64 {
    arg(a, k).and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("plugin") => {
            let dir = plugin::default_dir();
            let sub = a.get(1).map(String::as_str).unwrap_or("status");
            let exe = std::env::current_exe().ok();
            match sub {
                "status" => println!("{}\n({})", plugin::message(&plugin::status(&dir, plugin::PLUGIN_VERSION)), dir.display()),
                "check-update" => match plugin::check_online() {
                    Ok(v) => println!("Latest online: v{v} / オンライン最新: v{v}"),
                    Err(e) => eprintln!("{e}"),
                },
                "install-online" => match plugin::install_online(&dir) {
                    Ok(o) => println!("{}", o.message),
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(1)
                    }
                },
                "install" | "install-latest" => {
                    let c = if sub == "install" { plugin::Choice::IfMissing } else { plugin::Choice::InstallLatest };
                    match plugin::ensure(&dir, plugin::PLUGIN_VERSION, exe.as_deref(), c) {
                        Ok(o) => println!("{}", o.message),
                        Err(e) => {
                            eprintln!("install failed / 失敗: {e}");
                            std::process::exit(1)
                        }
                    }
                }
                _ => usage(),
            }
        }
        Some("selftest") => std::process::exit(rfold::selftest::print_and_code()),
        Some("fit") => {
            let i = fold::Input {
                params_b: num(&a, "--params-b", 70.0),
                quant: arg(&a, "--quant").unwrap_or("Q4_K_M".into()),
                vram_gib: num(&a, "--vram-gib", 24.0),
                ram_gib: num(&a, "--ram-gib", 64.0),
                layers: num(&a, "--layers", 61.0) as u64,
                moe_expert_fraction: num(&a, "--moe-fraction", 0.0),
                ctx: num(&a, "--ctx", 8192.0) as u64,
                mla: if a.iter().any(|x| x == "--mla") { Some((num(&a, "--kv-rank", 512.0) as u64, num(&a, "--rope-dim", 64.0) as u64)) } else { None },
                mha: (num(&a, "--heads", 64.0) as u64, num(&a, "--k-dim", 128.0) as u64, num(&a, "--v-dim", 128.0) as u64),
            };
            match fold::report(&i) {
                Ok(r) => print!("{r}"),
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(2)
                }
            }
        }
        Some("speed") => {
            let t = |gb: &str, bw: &str, d: f64| rfold::speed::Tier { bytes_per_token: num(&a, gb, 0.0) * 1e9, bandwidth: num(&a, bw, d) * 1e9 };
            let v = rfold::speed::tokens_per_second(&[t("--vram-gb-per-token", "--vram-bw", 900.0), t("--ram-gb-per-token", "--ram-bw", 60.0), t("--ssd-gb-per-token", "--ssd-bw", 5.0)]);
            println!("upper bound {v:.2} tokens/s (memory reads only) / 上限 {v:.2} トークン/秒(メモリー読み出しだけの計算)");
        }
        Some("index") => {
            let Some(p) = a.get(1) else { return usage() };
            let mut f = std::fs::File::open(p).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1)
            });
            let total = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
            let mut buf = Vec::new();
            // header only: up to 256 MiB is far more than any model header
            f.by_ref().take(256 << 20).read_to_end(&mut buf).ok();
            match modelindex::read_index_with_len(&buf, total) {
                Ok(t) => {
                    let l = modelindex::layout(&t);
                    println!("{} tensors, {} layers / テンソル{}個、層{}", t.len(), l.layers.len(), t.len(), l.layers.len());
                    for (i, r) in l.layers.iter().enumerate() {
                        println!("layer {i}: {} bytes", r.end - r.start);
                    }
                    for (n, r, lk) in l.others {
                        println!("{n}: {} bytes{}", r.end - r.start, if lk { " (lookup)" } else { "" });
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(2)
                }
            }
        }
        None => interactive(),
        _ => usage(),
    }
}

/// Double-click / no arguments: install the plugin if missing, show the state in EN/JA, wait before closing.
fn interactive() {
    let dir = plugin::default_dir();
    let exe = std::env::current_exe().ok();
    println!("RFold {}\nRFold {}\n", plugin::PLUGIN_VERSION, plugin::PLUGIN_VERSION);
    match plugin::ensure(&dir, plugin::PLUGIN_VERSION, exe.as_deref(), plugin::Choice::IfMissing) {
        Ok(o) => println!("{}\n({})", o.message, dir.display()),
        Err(e) => println!("install failed / 導入に失敗しました: {e}\n({})", dir.display()),
    }
    println!("\nCommands / コマンド: rfold plugin [status|install|install-latest|check-update|install-online]  /  rfold fit ...  /  rfold index FILE");
    println!("\nPress Enter to close. / Enter キーで閉じます。");
    let mut l = String::new();
    let _ = std::io::stdin().read_line(&mut l);
}

fn usage() {
    println!("rfold plugin [status|install|install-latest|check-update|install-online]\nrfold fit --params-b 671 --quant Q2_K --vram-gib 24 --ram-gib 256 --layers 61 --moe-fraction 0.95 --ctx 8192 [--mla]\nrfold speed --vram-gb-per-token 2 --ram-gb-per-token 3 --ssd-gb-per-token 0 [--vram-bw 900 --ram-bw 60 --ssd-bw 5]\nrfold index MODEL.gguf|MODEL.safetensors");
}
