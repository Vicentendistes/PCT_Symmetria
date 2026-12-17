# Paper Experiment Configs (`configs/paper/`)

Clean, gap-free YAML configurations for the paper branch (`symmetry-detection-pct` branch `paper`).
All thesis-era configs (`E01..E21`, `O01..O06`, `legacy` attention, `*_old.yaml`) remain preserved in Git tag `tesis-aprobada-v1`.

## Layout

* **`core/` (Tier 1 — Mandatory for the paper, multi-seed on `Hard-100k`):**
  * `pct_mha_l14_rsd03.yaml` — Final model (`T1-1`, ex-`E20`: 14 layers, `hidden=256`, `heads=8`, `M=32`, `w_rsd=0.3`).
  * `pct_mha_l14_rsd01.yaml` — Core ablation (`T1-2`, ex-`E16`: `w_rsd=0.1`).
  * `pct_mha_l14_no_rsd.yaml` — Core ablation (`T1-2`, ex-`E19`: `w_rsd=0.0`).
  * `pct_mha_l6_rsd01.yaml` — Core ablation (`T1-2`, ex-`E14`: 6 layers, `w_rsd=0.1`).
  * `pointnet_dense.yaml` — Core ablation (`T1-2`, PointNet dense baseline under identical protocol; uses `w_rsd=0.3` to match `E20`, see Protocol Clarifications below).
  * `pointnet_global_fair.yaml` — Fair PointNet global control (`T1-3`, **new module added in the `paper` refactor**, not inherited from thesis: identical PointNet backbone, `GlobalPlaneHead`, `SymPointLoss`, AdamW/Cosine, SO(3) rotation, 200 epochs).
* **`ablations/` (Tier 2 — Architecture, attention, heads, SO(3)):**
  * `pct_mha_l14_rsd03_no_rot.yaml` — Controlled SO(3) ablation (`T2-1`, ex-`E21` with matched patience `50`).
  * `pct_mha_l6_no_ffn.yaml` — MHOA without FFN (`T2-2`, `mha_ffn_ratio: 0`).
  * `pct_mha_l14_pct_attn.yaml` — PCT-like column-renormalized attention (`ex-E17`, `mha_attention_mode: "pct"`).
  * `pct_mha_l14_global_head.yaml` — PCT-MHA L14 with `GlobalPlaneHead` (`T2-6`, **new module in `paper`**).
  * `pct_mha_l14_query_head.yaml` — PCT-MHA L14 with `QueryAttentionPlaneHead` without DBSCAN (`T2-6`, **new module in `paper`**).
  * `pointnet_dense_param_matched.yaml` — Parameter-matched PointNetDense (~10.5M params, `T2-4`).
* **`baselines/` (Historical reproduction via `main_pointnet.py`):**
  * `pointnet_global_santelices_hard100k.yaml` — Original Santelices baseline protocol (`batch_format: "legacy"`, `32-true` kept intentionally for historical reproduction).

* **`finetune/` (Transferencia a ShapeNet-850, ejecutable en Colab con `notebooks/colab_paper_runner.ipynb`):**
  * `e20_shapenet_ft.yaml` — Fine-tuning de `E20` (`--init-from-checkpoint E20.ckpt`), `lr=3e-5`, `80` épocas, `EarlyStopping(patience=25)`, `B=32 × acc=2`.
  * `e20_shapenet_scratch.yaml` — Control desde cero (misma arquitectura y folds), `lr=1e-4`, `150` épocas, `EarlyStopping(patience=40)`.
  * Datos: `python utils/split_shapenet.py` genera `data/ShapeNet_Symmetry_850-folds/fold_{0,1,2}/{train,valid,test}.h5` (3 tests disjuntos estratificados por nº de planos `K`, `seed=42`, cobertura 850/850). Pasar `--dataset .../fold_k`; evaluar transferencia en `ScanObject_Symmetry_Final`.

## Protocol Clarifications (Thesis vs `paper` Branch)
* **New modular heads (not thesis legacy):** In the approved thesis (`tesis-aprobada-v1`), only the dense head (for PCT variants and `PointNetDense`) plus the historical Santelices 32-MLP global baseline (`PN-G`) were trained. `GlobalPlaneHead`, `QueryAttentionPlaneHead`, and `configs/paper/core/pointnet_global_fair.yaml` were newly introduced in the `paper` refactor to cleanly enable `T1-3` and `T2-6`.
* **`pointnet_dense.yaml` (`w_rsd=0.3` vs historical `0.1`):** `w_rsd` was our own design choice (not specified by Santelices). The historical thesis checkpoint `PN-D` was trained with `w_rsd=0.1`, whereas `configs/paper/core/pointnet_dense.yaml` sets `w_rsd=0.3` to match `E20` (`pct_mha_l14_rsd03.yaml`) so that architectural comparisons use the exact same loss weights (comparing `0.1` vs `0.3` on `PointNetDense` remains optional if needed).
* **Pre-run LR sweep for `pointnet_global_fair` (`T1-3`):** `pointnet_global_fair.yaml` currently sets `learning_rate: 3e-4` (vs `1e-4` in `pointnet_dense.yaml`). Once GPU usage is explicitly authorized by the user, run a short LR sweep (`1e-4`, `3e-4`, `1e-3` for ~30–50 epochs) before launching the full 200-epoch `T1-3` training.
* **Anchor supervision (`cent_mode: "plane"` + `cent_reg_weight: 0.05`) & antipodal-invariant Hungarian offset:**
  * In Python (`LightningSymmetryModel` / `SymPointLoss`), `cent_mode` defaults to `"origin"` (and `use_conf_logits=False`) to guarantee 100% backward compatibility when loading historical thesis checkpoints (`E11..E21`, `O01..O06`).
  * All new `configs/paper/{core,ablations}/*.yaml` explicitly enable `cent_mode: "plane"` with `cent_reg_weight: 0.05`, supervising the point-to-plane distance from the predicted anchor to the true GT plane `(G_p, G_n)` (with mild L1 regularization to prevent drift along the plane) instead of forcing anchors to `(0, 0, 0)` — critical for off-origin symmetry planes (e.g., ShapeNet / ScanObject).
  * `SymPointLoss` Hungarian matching `cost_offset` aligns `P_n` to the `G_n` hemisphere (`sign(dot)`) so antipodal normal matches (`P_n == -G_n`) incur zero spurious offset penalty on off-origin planes.
* **Seed-13 protocol homogeneity:** Historical thesis seed `13` checkpoints used `32-true`, `B=16 × acc=4`, `cent_mode="origin"`, and rotated validation, whereas the `paper` protocol uses `16-mixed`, `B=64 × acc=1`, `cent_mode="plane"`, and deterministic unrotated validation (`IdentityTransform`). For clean `mean ± std` reporting on core models, prefer running 3 homogeneous seeds (`13, 17, 29`) under the `paper` protocol (or explicitly document any mixed-protocol comparison).

## Notes on Defaults (`T0-0` Verified Preset)
* **Validated training preset (`T0-0` closed on RELELA RTX 3090 + RTX A6000):**
  * `trainer.precision: 16-mixed` (**10-bit mantissa FP16 AMP** + FP32 forced in prediction heads, unit-normal normalization, and `SymPointLoss` + `use_conf_logits: true`). Preferred over `bf16-mixed` because `bf16`'s 7-bit mantissa causes 6.3× larger forward angular drift (`p99=0.176°`, `max=1.26°` > `1.0°`) and `-0.81` to `-1.53 pts` drop on `Filtered mAP_Std` at `1.0°`, whereas `16-mixed` matches/exceeds strict `FP32` (`0.7080` vs `0.7008` `Filtered mAP_Std`, `p99=0.028°`, `0.000% > 0.5°`, `0–1` GradScaler drops) and works on all GPUs (Turing + Ampere).
  * `data.batch_size: 64`, `trainer.accumulate_grad_batches: 1` (effective batch size `64`, `7.94 GB` peak VRAM for `PCT-MHA L14`; `pct_mha_l14_pct_attn.yaml` uses `32 × 2` since `pct` attention does not use SDPA).
  * `data.preload_ram: true`, `data.n_workers: 0`, `data.pin_memory: true`, `model.gpu_random_rotation: true` (with `IdentityTransform` on CPU; `gpu_random_rotation: false` on `pct_mha_l14_rsd03_no_rot.yaml`), achieving `5.01 ms/shape` (`5.85 min/epoch` train on `Hard-100k`, **~20–22 h** for 200 epochs vs **~5.3 days** originally — **4.63×** vs clean baseline / **~6.5×** vs original thesis training).
  * `compile_model: false` (PyTorch `2.5.1+cu121` + Triton `3.1.0` hits CUDA illegal memory access on `InstanceNorm1d` + `SDPA`).
  * Evaluation always runs in pure `FP32` via Carril 2's unified evaluator (`src.metrics.evaluate`).
* For multi-seed runs (`13`, `17`, `29`), pass `--seed <S>` to `scripts/run_experiment.py` (or `--seed_everything=<S>` in LightningCLI).
