"""Controlled T0-0 training efficiency & precision benchmark for RELELA (and local smoke tests).

Measures:
  1. Throughput & peak VRAM across optimization presets (baseline manual fp32 vs SDPA fp32
     vs bf16-mixed vs 16-mixed vs RAM preload + GPU SO(3) rotation vs torch.compile).
  2. Convergence equivalence (e.g. 20 epochs on Hard-10k, identical seed) comparing fp32 vs
     bf16-mixed vs 16-mixed evaluated with Carril 2's unified evaluator (mAP_Sym, mAP_Std,
     PHC, micro F1, MAE deg, Exact) to verify zero degradation under the 1° threshold.

Example usage on RELELA:
  python scripts/benchmark_t00.py \
    --mode both \
    --throughput-dataset ~/paper_cache/Symmetria-Hard-100k-preproc \
    --convergence-dataset ~/paper_cache/Symmetria-Hard-10k-preproc \
    --output-dir ~/paper_runs_local/t00_benchmark \
    --with-compile
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightning
import torch
from lightning.pytorch.callbacks import ModelCheckpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset.SymDataModule import SymDataModule
from src.dataset.transforms.IdentityTransform import IdentityTransform
from src.dataset.transforms.RandomRotation import RandomRotation
from src.metrics.adapters import evaluate_dense_checkpoint
from src.metrics.core import aggregate_group
from src.metrics.postprocess import PostprocessConfig
from src.model.LightningSymmetryModel import LightningSymmetryModel


@dataclass(frozen=True)
class Preset:
    name: str
    precision: str
    batch_size: int
    accumulate_grad_batches: int
    mha_use_sdpa: bool
    use_conf_logits: bool
    n_workers: int
    pin_memory: bool
    preload_ram: bool
    gpu_random_rotation: bool
    fused_optimizer: bool
    matmul_precision: str = "high"  # "highest" (strict FP32, no TF32) or "high" (TF32 ON)
    compile_model: bool = False
    debug_nan_grads: bool = False


def default_throughput_presets(with_compile: bool = False) -> list[Preset]:
    presets = [
        Preset(
            name="baseline_fp32_strict_b16_acc4",
            precision="32-true",
            batch_size=16,
            accumulate_grad_batches=4,
            mha_use_sdpa=False,
            use_conf_logits=False,
            n_workers=0,
            pin_memory=False,
            preload_ram=False,
            gpu_random_rotation=False,
            fused_optimizer=False,
            matmul_precision="highest",
            debug_nan_grads=True,
        ),
        Preset(
            name="opt_fp32_strict_b64_acc1",
            precision="32-true",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=4,
            pin_memory=True,
            preload_ram=False,
            gpu_random_rotation=False,
            fused_optimizer=True,
            matmul_precision="highest",
        ),
        Preset(
            name="opt_fp32_tf32_b64_acc1",
            precision="32-true",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=4,
            pin_memory=True,
            preload_ram=False,
            gpu_random_rotation=False,
            fused_optimizer=True,
            matmul_precision="high",
        ),
        Preset(
            name="opt_bf16_b64_acc1",
            precision="bf16-mixed",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=4,
            pin_memory=True,
            preload_ram=False,
            gpu_random_rotation=False,
            fused_optimizer=True,
        ),
        Preset(
            name="opt_fp16_b64_acc1",
            precision="16-mixed",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=4,
            pin_memory=True,
            preload_ram=False,
            gpu_random_rotation=False,
            fused_optimizer=True,
        ),
        Preset(
            name="opt_bf16_b64_ram_gpurot",
            precision="bf16-mixed",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=0,
            pin_memory=True,
            preload_ram=True,
            gpu_random_rotation=True,
            fused_optimizer=True,
        ),
        Preset(
            name="opt_fp16_b64_ram_gpurot",
            precision="16-mixed",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=0,
            pin_memory=True,
            preload_ram=True,
            gpu_random_rotation=True,
            fused_optimizer=True,
        ),
    ]
    if with_compile:
        presets.append(
            Preset(
                name="opt_bf16_b64_ram_compile",
                precision="bf16-mixed",
                batch_size=64,
                accumulate_grad_batches=1,
                mha_use_sdpa=True,
                use_conf_logits=True,
                n_workers=0,
                pin_memory=True,
                preload_ram=True,
                gpu_random_rotation=True,
                fused_optimizer=True,
                compile_model=True,
            )
        )
    return presets


def default_convergence_presets() -> list[Preset]:
    return [
        Preset(
            name="conv_fp32_strict_b64_acc1",
            precision="32-true",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=0,
            pin_memory=True,
            preload_ram=True,
            gpu_random_rotation=True,
            fused_optimizer=True,
            matmul_precision="highest",
        ),
        Preset(
            name="conv_fp32_tf32_b64_acc1",
            precision="32-true",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=0,
            pin_memory=True,
            preload_ram=True,
            gpu_random_rotation=True,
            fused_optimizer=True,
            matmul_precision="high",
        ),
        Preset(
            name="conv_bf16_b64_acc1",
            precision="bf16-mixed",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=0,
            pin_memory=True,
            preload_ram=True,
            gpu_random_rotation=True,
            fused_optimizer=True,
            matmul_precision="high",
        ),
        Preset(
            name="conv_fp16_b64_acc1",
            precision="16-mixed",
            batch_size=64,
            accumulate_grad_batches=1,
            mha_use_sdpa=True,
            use_conf_logits=True,
            n_workers=0,
            pin_memory=True,
            preload_ram=True,
            gpu_random_rotation=True,
            fused_optimizer=True,
            matmul_precision="high",
        ),
    ]


def _apply_matmul_precision(matmul_precision: str) -> None:
    torch.set_float32_matmul_precision(matmul_precision)
    if torch.cuda.is_available():
        allow_tf32 = matmul_precision != "highest"
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32


class _GradScalerTrackerCallback(lightning.Callback):
    """Track GradScaler scale drops (overflow/skipped steps) during 16-mixed runs."""

    def __init__(self) -> None:
        self.prev_scale: float | None = None
        self.scale_drops: int = 0
        self.final_scale: float | None = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        scaler = getattr(getattr(trainer, "precision_plugin", None), "scaler", None)
        if scaler is None:
            return
        cur_scale = float(scaler.get_scale())
        if self.prev_scale is not None and cur_scale < self.prev_scale:
            self.scale_drops += 1
        self.prev_scale = cur_scale
        self.final_scale = cur_scale


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except RuntimeError:
            pass


def _build_model_and_dm(
    preset: Preset,
    dataset_path: str,
    *,
    num_layers: int = 14,
    hidden_dim: int = 256,
    num_heads: int = 8,
    w_rsd: float = 0.3,
) -> tuple[LightningSymmetryModel, SymDataModule]:
    model = LightningSymmetryModel(
        encoder_type="PCT_MHA",
        head_type="dense",
        learning_rate=1e-4,
        weight_decay=1e-4,
        amount_of_plane_normals_predicted=32,
        w_conf=1.0,
        w_vec=1.0,
        w_cent=1.0,
        w_rsd=w_rsd,
        input_channels=3,
        hidden_dim=hidden_dim,
        num_oa_layers=num_layers,
        num_heads=num_heads,
        mha_attention_mode="standard",
        mha_use_sdpa=preset.mha_use_sdpa,
        use_conf_logits=preset.use_conf_logits,
        fused_optimizer=preset.fused_optimizer,
        compile_model=preset.compile_model,
        debug_nan_grads=preset.debug_nan_grads,
        gpu_random_rotation=preset.gpu_random_rotation,
    )
    train_transform = IdentityTransform() if preset.gpu_random_rotation else RandomRotation()
    dm = SymDataModule(
        dataset_path=dataset_path,
        batch_size=preset.batch_size,
        transform=train_transform,
        val_transform=IdentityTransform(),
        n_workers=preset.n_workers,
        persistent_workers=preset.n_workers > 0,
        pin_memory=preset.pin_memory,
        preload_ram=preset.preload_ram,
    )
    return model, dm


class _StepTimerCallback(lightning.Callback):
    def __init__(self, warmup_batches: int) -> None:
        self.warmup_batches = warmup_batches
        self.measured_batches = 0
        self.t_start: float | None = None
        self.t_end: float | None = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        if batch_idx == self.warmup_batches:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.t_start = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if batch_idx >= self.warmup_batches:
            self.measured_batches += 1
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.t_end = time.perf_counter()


def run_throughput_benchmark(
    dataset_path: str,
    presets: list[Preset],
    *,
    output_dir: Path | None = None,
    warmup_batches: int = 12,
    measure_batches: int = 60,
    seed: int = 13,
    num_layers: int = 14,
    hidden_dim: int = 256,
    num_heads: int = 8,
    gpu_index: int = 0,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for preset in presets:
        _cleanup_cuda()
        _apply_matmul_precision(preset.matmul_precision)
        lightning.seed_everything(seed, workers=True)
        print(
            f"\n[Throughput] Running preset={preset.name} "
            f"({preset.precision}, matmul={preset.matmul_precision}, B={preset.batch_size}, acc={preset.accumulate_grad_batches})..."
        )

        # Keep total shapes measured comparable across batch sizes
        eff_measure = max(8, int(round(measure_batches * (16 / preset.batch_size))))
        eff_warmup = max(4, int(round(warmup_batches * (16 / preset.batch_size))))
        total_batches = eff_warmup + eff_measure

        row: dict[str, Any] = {
            "preset": preset.name,
            "config": asdict(preset),
            "status": "ok",
        }
        try:
            t_init0 = time.perf_counter()
            model, dm = _build_model_and_dm(
                preset,
                dataset_path,
                num_layers=num_layers,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
            )
            dm.setup("fit")
            n_train_shapes = len(dm.train_dataset)
            setup_s = time.perf_counter() - t_init0

            timer = _StepTimerCallback(warmup_batches=eff_warmup)
            trainer = lightning.Trainer(
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                devices=[gpu_index] if torch.cuda.is_available() else 1,
                precision=preset.precision,
                max_epochs=1,
                limit_train_batches=total_batches,
                limit_val_batches=0,
                accumulate_grad_batches=preset.accumulate_grad_batches,
                gradient_clip_val=1.0,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                callbacks=[timer],
            )
            trainer.fit(model, datamodule=dm)
            dm.teardown("fit")

            elapsed = (timer.t_end - timer.t_start) if (timer.t_start and timer.t_end) else 0.0
            shapes_measured = timer.measured_batches * preset.batch_size
            ms_per_shape = (elapsed / max(1, shapes_measured)) * 1000.0
            est_hard100k_min = (ms_per_shape * 70_000) / 1000.0 / 60.0
            est_dataset_min = (ms_per_shape * n_train_shapes) / 1000.0 / 60.0
            peak_vram_gb = (
                torch.cuda.max_memory_allocated(gpu_index) / (1024**3)
                if torch.cuda.is_available()
                else 0.0
            )
            row.update(
                {
                    "setup_s": round(setup_s, 2),
                    "measured_batches": timer.measured_batches,
                    "measured_shapes": shapes_measured,
                    "ms_per_shape": round(ms_per_shape, 3),
                    "shapes_per_sec": round(1000.0 / max(ms_per_shape, 1e-6), 2),
                    "est_train_epoch_min_70k": round(est_hard100k_min, 2),
                    "est_train_epoch_min_dataset": round(est_dataset_min, 2),
                    "peak_vram_gb": round(peak_vram_gb, 3),
                }
            )
            print(
                f"  -> {ms_per_shape:.2f} ms/shape | est 70k train epoch = {est_hard100k_min:.2f} min | "
                f"VRAM = {peak_vram_gb:.2f} GB | setup = {setup_s:.1f}s"
            )
        except Exception as exc:
            row["status"] = f"error: {type(exc).__name__}: {exc}"
            print(f"  -> FAILED: {row['status']}")
        finally:
            _cleanup_cuda()

        results.append(row)
        if output_dir is not None:
            (output_dir / "throughput_results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
    return results


def run_convergence_benchmark(
    dataset_path: str,
    output_dir: Path,
    presets: list[Preset],
    *,
    max_epochs: int = 20,
    seed: int = 13,
    num_layers: int = 14,
    hidden_dim: int = 256,
    num_heads: int = 8,
    gpu_index: int = 0,
    eval_workers: int = 4,
    eval_max_shapes: int | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    test_h5 = Path(dataset_path) / "test.h5"

    for preset in presets:
        _cleanup_cuda()
        _apply_matmul_precision(preset.matmul_precision)
        lightning.seed_everything(seed, workers=True)
        run_dir = output_dir / preset.name
        run_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"\n[Convergence] Training {preset.name} ({preset.precision}, matmul={preset.matmul_precision}) "
            f"for {max_epochs} epochs on {dataset_path}..."
        )

        row: dict[str, Any] = {
            "preset": preset.name,
            "config": asdict(preset),
            "max_epochs": max_epochs,
            "seed": seed,
            "status": "ok",
        }
        try:
            model, dm = _build_model_and_dm(
                preset,
                dataset_path,
                num_layers=num_layers,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
            )
            ckpt_cb = ModelCheckpoint(
                dirpath=str(run_dir),
                filename="best",
                monitor="val_loss",
                mode="min",
                save_top_k=1,
                save_last=False,
            )
            scaler_cb = _GradScalerTrackerCallback()
            trainer = lightning.Trainer(
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                devices=[gpu_index] if torch.cuda.is_available() else 1,
                precision=preset.precision,
                max_epochs=max_epochs,
                accumulate_grad_batches=preset.accumulate_grad_batches,
                gradient_clip_val=1.0,
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                callbacks=[ckpt_cb, scaler_cb],
            )
            t0 = time.perf_counter()
            trainer.fit(model, datamodule=dm)
            wall_s = time.perf_counter() - t0
            dm.teardown("fit")

            peak_vram_gb = (
                torch.cuda.max_memory_allocated(gpu_index) / (1024**3)
                if torch.cuda.is_available()
                else 0.0
            )
            best_ckpt = Path(ckpt_cb.best_model_path)
            best_val_loss = float(ckpt_cb.best_model_score.item()) if ckpt_cb.best_model_score is not None else None

            del trainer, model, dm
            _cleanup_cuda()

            # Evaluate every checkpoint with the exact same strict FP32 Judge (no TF32)
            _apply_matmul_precision("highest")
            eval_res = evaluate_dense_checkpoint(
                best_ckpt,
                test_h5,
                post_config=PostprocessConfig(mode="dbscan", dbscan_backend="veronese_ball_tree"),
                eval_kwargs={"angle_threshold_deg": 1.0, "epsilon_rate": 0.01},
                device_str=f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu",
                batch_size=64,
                workers=eval_workers,
                max_shapes=eval_max_shapes,
                show_progress=False,
            )
            all_metrics = aggregate_group(eval_res.records)
            filt_metrics = aggregate_group(
                [r for r in eval_res.records if r.category not in ("cylinder", "revolution")]
            )

            row.update(
                {
                    "wall_s": round(wall_s, 2),
                    "sec_per_epoch": round(wall_s / max(1, max_epochs), 2),
                    "peak_vram_gb": round(peak_vram_gb, 3),
                    "best_val_loss": round(best_val_loss, 6) if best_val_loss is not None else None,
                    "scaler_scale_drops": scaler_cb.scale_drops,
                    "scaler_final_scale": scaler_cb.final_scale,
                    "all_mAP_sym": round(all_metrics["mAP_symmetria"], 4),
                    "all_mAP_std": round(all_metrics["mAP_standard"], 4),
                    "all_PHC": round(all_metrics["PHC"], 4),
                    "filt_mAP_sym": round(filt_metrics["mAP_symmetria"], 4),
                    "filt_mAP_std": round(filt_metrics["mAP_standard"], 4),
                    "filt_micro_f1": round(filt_metrics["micro_f1"], 4),
                    "filt_exact_match": round(filt_metrics["exact_match_rate"], 4),
                    "filt_mae_deg": round(filt_metrics["mae_deg_micro"], 4)
                    if filt_metrics["mae_deg_micro"] is not None
                    else None,
                }
            )
            print(
                f"  -> wall={wall_s:.1f}s ({row['sec_per_epoch']}s/ep) | val_loss={row['best_val_loss']} | "
                f"All mAP_Std={row['all_mAP_std']} | Filt mAP_Std={row['filt_mAP_std']} | "
                f"F1={row['filt_micro_f1']} | MAE={row['filt_mae_deg']} deg | VRAM={peak_vram_gb:.2f} GB"
            )
        except Exception as exc:
            row["status"] = f"error: {type(exc).__name__}: {exc}"
            print(f"  -> FAILED: {row['status']}")
        finally:
            _cleanup_cuda()

        results.append(row)
        (output_dir / "convergence_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled T0-0 efficiency & precision benchmark.")
    parser.add_argument("--mode", choices=["throughput", "convergence", "both"], default="both")
    parser.add_argument("--throughput-dataset", type=str, required=False)
    parser.add_argument("--convergence-dataset", type=str, required=False)
    parser.add_argument("--output-dir", type=str, default="logs/t00_benchmark")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--warmup-batches", type=int, default=12)
    parser.add_argument("--measure-batches", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--eval-max-shapes", type=int, default=None)
    parser.add_argument("--with-compile", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Tiny local smoke test (2 layers, small batches).")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(args.gpu) if torch.cuda.is_available() else "CPU",
        "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
    }
    print(f"Benchmark environment: {meta}")

    num_layers = 2 if args.smoke else 14
    hidden_dim = 64 if args.smoke else 256
    num_heads = 4 if args.smoke else 8

    summary: dict[str, Any] = {"meta": meta}

    if args.mode in ("throughput", "both"):
        if not args.throughput_dataset:
            raise ValueError("--throughput-dataset is required for throughput/both mode.")
        presets = default_throughput_presets(with_compile=args.with_compile)
        if args.smoke:
            presets = [
                Preset("smoke_fp32", "32-true", 4, 1, True, True, 0, True, False, False, True),
                Preset("smoke_fp16", "16-mixed", 4, 1, True, True, 0, True, True, True, True),
            ]
        tp_res = run_throughput_benchmark(
            args.throughput_dataset,
            presets,
            output_dir=out_dir,
            warmup_batches=2 if args.smoke else args.warmup_batches,
            measure_batches=4 if args.smoke else args.measure_batches,
            seed=args.seed,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            gpu_index=args.gpu,
        )
        summary["throughput"] = tp_res
        (out_dir / "throughput_results.json").write_text(json.dumps(tp_res, indent=2), encoding="utf-8")

    if args.mode in ("convergence", "both"):
        if not args.convergence_dataset:
            raise ValueError("--convergence-dataset is required for convergence/both mode.")
        presets = default_convergence_presets()
        if args.smoke:
            presets = [
                Preset("smoke_conv_fp32", "32-true", 4, 1, True, True, 0, False, False, True, True),
            ]
        conv_res = run_convergence_benchmark(
            args.convergence_dataset,
            out_dir,
            presets,
            max_epochs=1 if args.smoke else args.epochs,
            seed=args.seed,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            gpu_index=args.gpu,
            eval_workers=0 if args.smoke else args.eval_workers,
            eval_max_shapes=10 if args.smoke else args.eval_max_shapes,
        )
        summary["convergence"] = conv_res
        (out_dir / "convergence_results.json").write_text(json.dumps(conv_res, indent=2), encoding="utf-8")

    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark summary to {out_dir / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
