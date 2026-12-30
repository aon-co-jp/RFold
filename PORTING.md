# PORTING / 引っ越し用メモ (RFold 0.1.0, 2026-12-28)

**日本語**: `cargo test --release` で27件通過(PC上で確認)。同じ `plugin.rs`・`bifurcation.rs`・`sbm.rs` を x3mem(ブランチ tray-memory-2026-12-28)と aruaru-llm(ブランチ sbm-engram-2026-12-28)へ同梱済み。aruaru-llm は `opencuda-blas` のビルドスクリプトが環境で失敗するため全体コンパイル未確認。未了: GitHub公開(`gh repo create aon-co-jp/RFold --public --source . --push`)、実モデルでの速度測定、Macでの実機確認、MoE配置と`spill.rs`の接続、ライセンス決定。再開メッセージ: 「RFold の続き。PORTING.md を読み、cargo test を確認、上の未了を進める。秘密は出さない。返答は日本語のみ。」
**English**: 27 tests pass on the PC. The same `plugin.rs`, `bifurcation.rs`, `sbm.rs` are bundled in x3mem (branch tray-memory-2026-12-28) and aruaru-llm (branch sbm-engram-2026-12-28); aruaru-llm full compile is unverified (an `opencuda-blas` build script fails in this environment). Open: publish to GitHub, real-model speed measurements, real Mac check, wiring MoE placement to `spill.rs`, license. Resume: "Continuing RFold. Read PORTING.md, run cargo test, do the open items. Never show secrets. Reply in Japanese only."

## 2026-12-28 v0.2.0 (日本語 / English)
**日本語**: RNumPy を `src/np/` に取り込み(単体の `rnumpy` と同じコード)。`bifurcation::sample_qubo_array`、`Dense::from_array/to_array` を追加。`sbm::place_layers` は配列+分岐ソルバー経由に統一。`cargo test --release` 44 件成功。再開: x3mem/aruaru-llm の同梱コピーを v0.2.0 に更新、v0.2.0 のリリース登録(exe と .sha256 を対で)、速度測定。
**English**: RNumPy moved into `src/np/` (same code as standalone `rnumpy`). Added `bifurcation::sample_qubo_array`, `Dense::from_array/to_array`. `sbm::place_layers` now goes through arrays + the bifurcation solver. 44 tests pass. Resume: update the bundled copies in x3mem/aruaru-llm to v0.2.0, register the v0.2.0 release (exe + .sha256 together), measure speed.

## 2026-12-28 v0.2.1: `rfold selftest` (日本語 / English)
**日本語**: `src/selftest.rs` と `rfold selftest` を追加(7項目、合成データ、モデル不要)。PC での試験は `rfold selftest` を最初に実行し、NG の行を貼る。再開: x3mem/aruaru-llm の同梱コピーを v0.2.1 に揃え、`x3mem-rfold selftest` / `aruaru-llm rfold-plugin selftest` を足す。
**English**: Added `src/selftest.rs` and `rfold selftest` (7 checks, synthetic data, no model needed). On a PC, run `rfold selftest` first and paste any NG lines. Resume: sync the bundled copies in x3mem/aruaru-llm to v0.2.1 and add `x3mem-rfold selftest` / `aruaru-llm rfold-plugin selftest`.

## 2026-12-30 v0.3.0
**日本語**: GSB・`mla::Mla`・`engram` を追加。クラウドで `cargo test --release` 51件成功(PC は Rust がなく未確認)。次: A の自動探索、MLA の RoPE、実モデルでの確認。再開: 「RFold の続き。PORTING.md の末尾を読んで」
**English**: added GSB, `mla::Mla`, `engram`. 51 tests pass in the cloud (not run on the PC, no Rust there). Next: search A automatically, RoPE for MLA, try real models. Resume: "continue RFold, read the end of PORTING.md".
