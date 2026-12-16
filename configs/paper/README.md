# Paper Experiment Configs (`configs/paper/`)

Clean, gap-free YAML configurations for the paper branch (`symmetry-detection-pct` branch `paper`).
All thesis-era configs (`E01..E21`, `O01..O06`, `legacy` attention, `*_old.yaml`) remain preserved in Git tag `tesis-aprobada-v1`.

## Layout

* **`core/` (Tier 1 — Mandatory for the paper, multi-seed on `Hard-100k`):**
  * `pct_mha_l14_rsd03.yaml` — Final model (`T1-1`, ex-`E20`: 14 layers, `hidden=256`, `heads=8`, `M=32`, `w_rsd=0.3`).
  * `pct_mha_l14_rsd01.yaml` — Core ablation (`T1-2`, ex-`E16`: `w_rsd=0.1`).
  * `pct_mha_l14_no_rsd.yaml` — Core ablation (`T1-2`, ex-`E19`: `w_rsd=0.0`).
  * `pct_mha_l6_rsd01.yaml` — Core ablation (`T1-2`, ex-`E14`: 6 layers, `w_rsd=0.1`).
  * `pointnet_dense.yaml` — Core ablation (`T1-2`, PointNet dense baseline under identical protocol).
  * `pointnet_global_fair.yaml` — Fair PointNet global control (`T1-3`: identical PointNet backbone, `SymPointLoss`, AdamW/Cosine, SO(3) rotation, 200 epochs).
* **`ablations/` (Tier 2 — Architecture, attention, heads, SO(3)):**
  * `pct_mha_l14_rsd03_no_rot.yaml` — Controlled SO(3) ablation (`T2-1`, ex-`E21` with matched patience `50`).
  * `pct_mha_l6_no_ffn.yaml` — MHOA without FFN (`T2-2`, `mha_ffn_ratio: 0`).
  * `pct_mha_l14_pct_attn.yaml` — PCT-like column-renormalized attention (`ex-E17`, `mha_attention_mode: "pct"`).
  * `pct_mha_l14_global_head.yaml` — PCT-MHA L14 with global prediction head (`T2-6`).
  * `pct_mha_l14_query_head.yaml` — PCT-MHA L14 with cross-attention query head without DBSCAN (`T2-6`).
  * `pointnet_dense_param_matched.yaml` — Parameter-matched PointNetDense (~10.4M params, `T2-4`).
* **`baselines/` (Historical reproduction via `main_pointnet.py`):**
  * `pointnet_global_santelices_hard100k.yaml` — Original Santelices baseline protocol (`batch_format: "legacy"`).

## Notes on Defaults & `T0-0` Benchmark Overrides
* Exact, zero-drift optimizations are enabled by default: `mha_use_sdpa: true` (contiguous `EFFICIENT_ATTENTION`), vectorized `SymPointLoss`, `use_conf_logits: true`, `fused_optimizer: true`, deterministic `val_transform: IdentityTransform`, `n_workers: 4`, `pin_memory: true`.
* `precision: 32-true` remains the default until the controlled RELELA `T0-0` benchmark validates `bf16-mixed` / `16-mixed` convergence against the `1°` threshold (override via `--trainer.precision=bf16-mixed --data.batch_size=64 --trainer.accumulate_grad_batches=1`).
* For multi-seed runs (`13`, `17`, `29`), override `--seed_everything=<S>` (and `dataset_path` when using local cache `~/paper_cache/...`).
