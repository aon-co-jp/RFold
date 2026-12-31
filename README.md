# RFold

**日本語**: 少ないGPUで大きなLLMを動かす「折りたたみ」の計算と計画を、依存なしの純Rustにまとめたライブラリ+CLI。(1) `mla`: KVキャッシュを潜在ベクトルへ折りたたんだときの大きさ(DeepSeek MLA)。(2) `quant`: 量子化後の重みの大きさ。(3) `moe`: 専門家(エキスパート)をホストRAMへ逃がす配置(`--n-cpu-moe`相当)。(4) `bifurcation`: 東芝の疑似量子と同じ考え方のシミュレーテッド分岐(bSB/dSB/加熱、Ising/QUBO、疎行列、スレッド並列)。(5) `sbm`: 層をVRAM/RAM/ディスクのどこへ置くかの計画(Engram式の辞書引きテーブル分離を含む)。(6) `modelindex`: GGUF/safetensorsの索引から層ごとのバイト範囲を読む。(7) `plugin`: aruaru-llm と x3mem に同梱する共有プラグイン管理(先に入っていれば「既にインストール済みです」を日英で表示、「最新版をインストール」も選べる)。**すべて容量・式の見積もりで、速度は未測定。** 東芝のSQBM+やDeepSeek本体の実装ではない。
**English**: Dependency-free pure-Rust library + CLI for "folding" big LLMs onto few GPUs: `mla` (KV cache as a latent vector, DeepSeek MLA), `quant` (weight sizes), `moe` (experts offloaded to host RAM, like `--n-cpu-moe`), `bifurcation` (simulated bifurcation after Toshiba's quantum-inspired idea: bSB/dSB/heated, Ising/QUBO, sparse, threaded), `sbm` (VRAM/RAM/disk tier plan incl. Engram-style lookup-table split), `modelindex` (per-layer byte ranges from GGUF/safetensors headers), `plugin` (shared plugin manager bundled in aruaru-llm and x3mem: prints "already installed" in EN/JA if present; "install latest" selectable). **All figures are capacity/formula estimates; speed is unmeasured.** Not Toshiba's SQBM+ and not DeepSeek's code.

```
rfold plugin status|install|install-latest
rfold fit --params-b 671 --quant Q2_K --vram-gib 24 --ram-gib 256 --layers 61 --moe-fraction 0.95 --mla
rfold index MODEL.gguf
```
Sources: DeepSeek Engram arXiv 2601.07372, mHC arXiv 2512.24880; Goto et al. Sci. Adv. 2019/2021; llama.cpp `--n-cpu-moe`.

## v0.2.0: RNumPy を同梱 / RNumPy bundled (`rfold::np`)
**日本語**: RFold は NumPy の Rust 版(RNumPy、`rfold::np`)を中に含み、アルゴリズムは同じ配列を共有します。東芝式の分岐ソルバー(`bifurcation::sample_qubo_array`)は `np::Array` を受け取り `np::Array` を返し、層の配置(`sbm::place_layers` / `plan_tiers`)の QUBO も、この配列とソルバーを必ず通ります(以前の別ソルバーは、配列が使えないときの予備だけ)。RNumPy は float64 のみ・view なし・FFT なしの一部です(`NUMPY-MAP.md`)。速度は未測定。
**English**: RFold now contains the Rust NumPy (RNumPy, `rfold::np`) and its algorithms share one array type: the bifurcation solver (`bifurcation::sample_qubo_array`) takes and returns `np::Array`, and the layer placement (`sbm::place_layers` / `plan_tiers`) always builds its QUBO as an array and goes through that solver (the older solver is only a fallback). RNumPy is a subset: f64 only, no views, no FFT (`NUMPY-MAP.md`). Speed is unmeasured.

## 自己診断 / Self test (v0.2.1)
`rfold selftest` — **日本語**: モデルファイルなしで、np・分岐ソルバー(全探索と比較)・max-cut・fit・モデル索引(合成 safetensors)・層配置・プラグイン(二度入れて「既に」)を確認します。動作確認のみで速度は測りません。**English**: checks np, the bifurcation solver (vs brute force), max-cut, fit, the model index (synthetic safetensors), tier placement and the plugin (second install says "already") with no model file. It proves the code runs; it does not measure speed.

## v0.3.0: GSB・MLA の注意計算・Engram / GSB, MLA attention, Engram
- **日本語**: `Mode::Generalized(A)`(東芝の第3世代 GSB。変数ごとの分岐パラメーター)、`mla::Mla`(KV を潜在ベクトルだけ保持して注意を計算)、`engram::Engram`(n-gram のハッシュ参照とゲート)を追加。いずれも論文の式から書いた実装で、東芝や DeepSeek のコードではありません。GSB の強さ A は問題ごとに探す必要があり、速くなるとは限りません。MLA は MLA 用に学習した重みが必要です(RoPE は未対応)。Engram は学習と畳み込みがありません。実モデルでは未確認です。
- **English**: adds `Mode::Generalized(A)` (GSB), `mla::Mla` (attention over a latent-only KV cache) and `engram::Engram` (hashed n-gram lookup with a gate), written from the papers' equations. A needs a per-problem search; MLA needs weights trained for MLA (no RoPE yet); Engram has no training or convolution. Not tried with real models.
- Goto, Hidaka, Tatsumura, Phys. Rev. Applied 25, 044011 (2026); DeepSeek-V2 arXiv 2405.04434; Engram arXiv 2601.07372.

## 2026-12-30: 調整・RoPE・学習・知識 / tuning, RoPE, training, knowledge
- **日本語**: `tune_generalized`(A の自動選択)、`polish`(仕上げの1スピン反転)、`Mla::attend_rope`、`engram::conv_fuse`・`Predictor`(表の学習)・`Knowledge`(`knowledge/digest.jsonl` を n-gram で引く。GitHub Actions が毎日更新、aruaru-db には保存しない)。測定は `cargo run --release --example measure -- ファイル...`。400点の最大カットは A=0.2 と離散型が同点(2883)。この文書類 111KB で学習した次の1バイト予測は、未学習部分で 53.6%(最頻バイトだけなら 24.2%)。言語モデルではありません。MLA は実モデルの重みでは未確認です。
- **English**: adds automatic A, greedy polish, rotary MLA, causal convolution, a trainable predictor and a digest-backed `Knowledge` lookup (updated daily by GitHub Actions, not stored in aruaru-db). On 111 KB of this repo's text, next-byte accuracy on the unseen tail is 53.6% (24.2% for the most common byte). MLA is not verified against real model weights.

## 2026-12-31: 速度の上限とエキスパート配置 / speed bound, expert placement
- **日本語**: `speed::tokens_per_second`(VRAM/RAM/SSD の帯域から生成速度の上限)、`speed::resident_experts`(よく使うエキスパートを GPU に残す)、`speed::compressed_kv_bytes`(KV の圧縮後の大きさ)。CLI は `rfold speed`。計算上の見積もりで、実測ではありません。考え方の参考: SSD-LLaMA arXiv 2609.18110、FluxMoE arXiv 2604.02715、DeepSeek-V4 の圧縮注意。いずれも実装の移植ではありません。
- **English**: adds a bandwidth-based decode speed upper bound, frequency-based expert residency and compressed KV size (`rfold speed`). Estimates, not measurements; ideas after SSD-LLaMA, FluxMoE and DeepSeek-V4 compressed attention, not ports of them.
