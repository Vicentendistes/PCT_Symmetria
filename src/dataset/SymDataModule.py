from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

import lightning
from torch.utils.data import DataLoader

from src.dataset.SymDataset import SymDataset, collate_dict_batch
from src.dataset.SymDatasetBatcher import SymDatasetBatcher
from src.dataset.SymDatasetItem import SymDatasetItem
from src.dataset.transforms.AbstractTransform import AbstractTransform
from src.dataset.transforms.IdentityTransform import IdentityTransform


def custom_collate_fn(item_list: List[SymDatasetItem]) -> SymDatasetBatcher:
    return SymDatasetBatcher(item_list)


class SymDataModule(lightning.LightningDataModule):
    """LightningDataModule for Symmetria/ShapeNet HDF5 datasets.

    Defaults to deterministic validation (`val_transform=IdentityTransform()`),
    PID-safe multiprocess HDF5 loading, `pin_memory=True`, and fast padded dict batches.
    Set `batch_format="batcher"` for `LightningSantelicesPointNet` (`main_pointnet.py`).
    """

    def __init__(
        self,
        dataset_path: str = "/path/to/dataset",
        predict_data_path: str = "/path/to/predict_data",
        batch_size: int = 16,
        transform: AbstractTransform = IdentityTransform(),
        val_transform: AbstractTransform = IdentityTransform(),
        shape_excluded: Optional[List[str]] = None,
        perturbation_excluded: Optional[List[str]] = None,
        does_predict_has_ground_truths: bool = False,
        collate_function: Optional[Callable] = None,
        shuffle: bool = True,
        n_workers: int = 4,
        persistent_workers: Optional[bool] = None,
        pin_memory: bool = True,
        preload_ram: bool = False,
        read_axes: bool = False,
        batch_format: str = "dict",
    ) -> None:
        super().__init__()
        if batch_format not in ("dict", "batcher"):
            raise ValueError(f"batch_format must be 'dict' or 'batcher', got {batch_format!r}")

        self.dataset_path = dataset_path
        self.predict_data_path = predict_data_path
        self.does_predict_has_ground_truths = does_predict_has_ground_truths
        self.batch_size = batch_size
        self.transform = transform
        self.val_transform = val_transform
        self.shuffle = shuffle
        self.n_workers = n_workers
        self.persistent_workers = (
            (n_workers > 0) if persistent_workers is None else (persistent_workers and n_workers > 0)
        )
        self.pin_memory = pin_memory
        self.preload_ram = preload_ram
        self.read_axes = read_axes
        self.batch_format = batch_format
        self.shape_excluded = [] if shape_excluded is None else list(shape_excluded)
        self.perturbation_excluded = (
            [] if perturbation_excluded is None else list(perturbation_excluded)
        )

        if collate_function is not None:
            self.collate_function = collate_function
        else:
            self.collate_function = (
                collate_dict_batch if batch_format == "dict" else custom_collate_fn
            )

        self.train_dataset: Optional[SymDataset] = None
        self.valid_dataset: Optional[SymDataset] = None
        self.test_dataset: Optional[SymDataset] = None
        self.predict_dataset: Optional[SymDataset] = None

    def _make_dataset(
        self,
        h5_path: Path | str,
        transform: AbstractTransform,
        has_ground_truth: bool,
    ) -> SymDataset:
        return SymDataset(
            data_source_path=str(h5_path),
            transform=transform,
            has_ground_truth=has_ground_truth,
            shape_excluded=self.shape_excluded,
            perturbation_excluded=self.perturbation_excluded,
            read_axes=self.read_axes,
            preload_ram=self.preload_ram,
            return_dict=(self.batch_format == "dict"),
        )

    def setup(self, stage: str) -> None:
        if stage == "fit":
            self.train_dataset = self._make_dataset(
                Path(self.dataset_path) / "train.h5",
                transform=self.transform,
                has_ground_truth=True,
            )
            self.valid_dataset = self._make_dataset(
                Path(self.dataset_path) / "valid.h5",
                transform=self.val_transform,
                has_ground_truth=True,
            )

        if stage == "validate" and self.valid_dataset is None:
            self.valid_dataset = self._make_dataset(
                Path(self.dataset_path) / "valid.h5",
                transform=self.val_transform,
                has_ground_truth=True,
            )

        if stage == "test":
            self.test_dataset = self._make_dataset(
                Path(self.dataset_path) / "test.h5",
                transform=IdentityTransform(),
                has_ground_truth=True,
            )

        if stage == "predict":
            self.predict_dataset = self._make_dataset(
                self.predict_data_path,
                transform=IdentityTransform(),
                has_ground_truth=self.does_predict_has_ground_truths,
            )

    def _make_loader(self, dataset: SymDataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            collate_fn=self.collate_function,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.n_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=self.pin_memory,
        )

    def train_dataloader(self) -> DataLoader:
        assert self.train_dataset is not None
        return self._make_loader(self.train_dataset, shuffle=self.shuffle)

    def val_dataloader(self) -> DataLoader:
        assert self.valid_dataset is not None
        return self._make_loader(self.valid_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        assert self.test_dataset is not None
        return self._make_loader(self.test_dataset, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        assert self.predict_dataset is not None
        return self._make_loader(self.predict_dataset, shuffle=False)

    def teardown(self, stage: Optional[str] = None) -> None:
        for ds in (
            self.train_dataset,
            self.valid_dataset,
            self.test_dataset,
            self.predict_dataset,
        ):
            if ds is not None:
                ds.close()
