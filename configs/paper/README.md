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

## Notes on Defaults (`T0-0` Verified Preset)
* **Validated training preset (`T0-0` closed on RELELA RTX 3090 + RTX A6000):**
  * `trainer.precision: 16-mixed` (**10-bit mantissa FP16 AMP** + FP32 forced in prediction heads, unit-normal normalization, and `SymPointLoss` + `use_conf_logits: true`). Preferred over `bf16-mixed` because `bf16`'s 7-bit mantissa causes 6.3× larger forward angular drift (`p99=0.176°`, `max=1.26°` > `1.0°`) and `-0.81` to `-1.53 pts` drop on `Filtered mAP_Std` at `1.0°`, whereas `16-mixed` matches/exceeds strict `FP32` (`0.7080` vs `0.7008` `Filtered mAP_Std`, `p99=0.028°`, `0.000% > 0.5°`, `0–1` GradScaler drops) and works on all GPUs (Turing + Ampere).
  * `data.batch_size: 64`, `trainer.accumulate_grad_batches: 1` (effective batch size `64`, `7.94 GB` peak VRAM for `PCT-MHA L14`; `pct_mha_l14_pct_attn.yaml` uses `32 × 2` since `pct` attention does not use SDPA).
  * `data.preload_ram: true`, `data.n_workers: 0`, `data.pin_memory: true`, `model.gpu_random_rotation: true` (with `IdentityTransform` on CPU; `gpu_random_rotation: false` on `pct_mha_l14_rsd03_no_rot.yaml`), achieving `5.01 ms/shape` (`5.85 min/epoch` train on `Hard-100k`, **~20–22 h** for 200 epochs vs **~5.3 days** originally — **4.63×** vs clean baseline / **~6.5×** vs original thesis training).
  * `compile_model: false` (PyTorch `2.5.1+cu121` + Triton `3.1.0` hits CUDA illegal memory access on `InstanceNorm1d` + `SDPA`).
  * Evaluation always runs in pure `FP32` via Carril 2's unified evaluator (`src.metrics.evaluate`).
* For multi-seed runs (`13`, `17`, `29`), pass `--seed <S>` to `scripts/run_experiment.py` (or `--seed_everything=<S>` in LightningCLI).
