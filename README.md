# RFold

**日本語**: 少ないGPUで大きなLLMを動かす「折りたたみ」の計算と計画を、依存なしの純Rustにまとめたライブラリ+CLI。(1) `mla`: KVキャッシュを潜在ベクトルへ折りたたんだときの大きさ(DeepSeek MLA)。(2) `quant`: 量子化後の重みの大きさ。(3) `moe`: 専門家(エキスパート)をホストRAMへ逃がす配置(`--n-cpu-moe`相当)。(4) `bifurcation`: 東芝の疑似量子と同じ考え方のシミュレーテッド分岐(bSB/dSB/加熱、Ising/QUBO、疎行列、スレッド並列)。(5) `sbm`: 層をVRAM/RAM/ディスクのどこへ置くかの計画(Engram式の辞書引きテーブル分離を含む)。(6) `modelindex`: GGUF/safetensorsの索引から層ごとのバイト範囲を読む。(7) `plugin`: aruaru-llm と x3mem に同梱する共有プラグイン管理(先に入っていれば「既にインストール済みです」を日英で表示、「最新版をインストール」も選べる)。**すべて容量・式の見積もりで、速度は未測定。** 東芝のSQBM+やDeepSeek本体の実装ではない。
**English**: Dependency-free pure-Rust library + CLI for "folding" big LLMs onto few GPUs: `mla` (KV cache as a latent vector, DeepSeek MLA), `quant` (weight sizes), `moe` (experts offloaded to host RAM, like `--n-cpu-moe`), `bifurcation` (simulated bifurcation after Toshiba's quantum-inspired idea: bSB/dSB/heated, Ising/QUBO, sparse, threaded), `sbm` (VRAM/RAM/disk tier plan incl. Engram-style lookup-table split), `modelindex` (per-layer byte ranges from GGUF/safetensors headers), `plugin` (shared plugin manager bundled in aruaru-llm and x3mem: prints "already installed" in EN/JA if present; "install latest" selectable). **All figures are capacity/formula estimates; speed is unmeasured.** Not Toshiba's SQBM+ and not DeepSeek's code.

```
rfold plugin status|install|install-latest
rfold fit --params-b 671 --quant Q2_K --vram-gib 24 --ram-gib 256 --layers 61 --moe-fraction 0.95 --mla
rfold index MODEL.gguf
```
Sources: DeepSeek Engram arXiv 2601.07372, mHC arXiv 2512.24880; Goto et al. Sci. Adv. 2019/2021; llama.cpp `--n-cpu-moe`.
