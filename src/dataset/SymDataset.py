from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, List, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from src.dataset.SymDatasetItem import SymDatasetItem
from src.dataset.transforms.AbstractTransform import AbstractTransform
from src.dataset.transforms.IdentityTransform import IdentityTransform


def _open_h5_readonly(path: Path) -> h5py.File:
    """Open HDF5 read-only without file locking (safe on NFS and multiprocess workers)."""
    try:
        return h5py.File(path, "r", locking=False)
    except TypeError:
        return h5py.File(path, "r")


class SymDataset(Dataset):
    """PID-safe HDF5 Dataset for Symmetria/ShapeNet point clouds and symmetry planes.

    Improvements over the thesis version:
      - PID-safe lazy HDF5 handle (`_pid` check + `__getstate__` + `close()`) with
        `locking=False`, safe across Windows `spawn`, Linux `fork`, and NFS `/data`.
      - Skips unused `axis_continue_symmetries` / `axis_discrete_symmetries` by default
        (`read_axes=False`) and avoids `copy.deepcopy(self.transform)` per sample in fast
        dict mode (`return_dict=True`).
      - Optional `preload_ram=True` loads all point clouds and planar symmetries into
        contiguous RAM once at startup (~860 MB for Hard-100k train), eliminating disk I/O.
    """

    def __init__(
        self,
        data_source_path: str,
        transform: AbstractTransform = IdentityTransform(),
        has_ground_truth: bool = True,
        shape_excluded: Optional[List[str]] = None,
        perturbation_excluded: Optional[List[str]] = None,
        debug: bool = False,
        read_axes: bool = False,
        preload_ram: bool = False,
        return_dict: bool = True,
    ) -> None:
        self.h5_path = Path(data_source_path)
        self.transform = transform
        self.has_ground_truth = has_ground_truth
        self.debug = debug
        self.shape_excluded = [] if shape_excluded is None else list(shape_excluded)
        self.perturbation_excluded = (
            [] if perturbation_excluded is None else list(perturbation_excluded)
        )
        self.read_axes = read_axes
        self.preload_ram = preload_ram
        self.return_dict = return_dict

        self.h5_file: Optional[h5py.File] = None
        self._pid: Optional[int] = None

        if self.debug:
            print(f"Reading HDF5 index in {self.h5_path}...")

        with _open_h5_readonly(self.h5_path) as f:
            all_keys = list(f.keys())

            self.keys: list[str] = []
            for key in all_keys:
                parts = key.split("-")
                if len(parts) >= 3:
                    if (
                        parts[1] not in self.shape_excluded
                        and parts[2] not in self.perturbation_excluded
                    ):
                        self.keys.append(key)
                else:
                    self.keys.append(key)

            self._ram_points: Optional[np.ndarray] = None
            self._ram_planar: Optional[list[Optional[np.ndarray]]] = None
            self._ram_axis_cont: Optional[list[Optional[np.ndarray]]] = None
            self._ram_axis_disc: Optional[list[Optional[np.ndarray]]] = None

            if self.preload_ram and self.keys:
                pts_list = []
                p_list: list[Optional[np.ndarray]] = []
                ac_list: list[Optional[np.ndarray]] = []
                ad_list: list[Optional[np.ndarray]] = []
                for key in self.keys:
                    grp = f[key]
                    pts_list.append(np.asarray(grp["points"][:], dtype=np.float32))
                    if self.has_ground_truth:
                        p_arr = np.asarray(grp["planar_symmetries"][:], dtype=np.float32)
                        p_list.append(p_arr.reshape(-1, 6) if p_arr.size > 0 else None)
                        if self.read_axes:
                            ac_arr = np.asarray(
                                grp["axis_continue_symmetries"][:], dtype=np.float32
                            )
                            ad_arr = np.asarray(
                                grp["axis_discrete_symmetries"][:], dtype=np.float32
                            )
                            ac_list.append(ac_arr if ac_arr.size > 0 else None)
                            ad_list.append(ad_arr if ad_arr.size > 0 else None)
                    else:
                        p_list.append(None)
                        if self.read_axes:
                            ac_list.append(None)
                            ad_list.append(None)
                self._ram_points = np.stack(pts_list, axis=0)
                self._ram_planar = p_list
                if self.read_axes:
                    self._ram_axis_cont = ac_list
                    self._ram_axis_disc = ad_list

        self.length = len(self.keys)
        if self.debug:
            print(f"{self.h5_path.name}: {self.length} valid shapes (preload_ram={self.preload_ram}).")

    def __len__(self) -> int:
        return self.length

    def close(self) -> None:
        if self.h5_file is not None:
            try:
                self.h5_file.close()
            finally:
                self.h5_file = None
                self._pid = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["h5_file"] = None
        state["_pid"] = None
        return state

    def __del__(self) -> None:
        self.close()

    def _ensure_open(self) -> h5py.File:
        pid = os.getpid()
        if self.h5_file is None or self._pid != pid:
            self.close()
            self.h5_file = _open_h5_readonly(self.h5_path)
            self._pid = pid
        return self.h5_file

    def __getitem__(self, idx: int):
        shape_id = self.keys[idx]

        planar_symmetries: Optional[torch.Tensor] = None
        axis_continue_symmetries: Optional[torch.Tensor] = None
        axis_discrete_symmetries: Optional[torch.Tensor] = None

        if self._ram_points is not None:
            points = torch.from_numpy(self._ram_points[idx].copy())
            if self.has_ground_truth and self._ram_planar is not None:
                p_arr = self._ram_planar[idx]
                if p_arr is not None:
                    planar_symmetries = torch.from_numpy(p_arr.copy())
                if self.read_axes:
                    if self._ram_axis_cont is not None and self._ram_axis_cont[idx] is not None:
                        axis_continue_symmetries = torch.from_numpy(self._ram_axis_cont[idx].copy())
                    if self._ram_axis_disc is not None and self._ram_axis_disc[idx] is not None:
                        axis_discrete_symmetries = torch.from_numpy(self._ram_axis_disc[idx].copy())
        else:
            h5_f = self._ensure_open()
            group = h5_f[shape_id]
            points = torch.from_numpy(np.asarray(group["points"][:], dtype=np.float32))

            if self.has_ground_truth:
                if "planar_symmetries" in group:
                    p_sym = np.asarray(group["planar_symmetries"][:], dtype=np.float32)
                    if p_sym.size > 0:
                        planar_symmetries = torch.from_numpy(p_sym.reshape(-1, 6))
                if self.read_axes:
                    if "axis_continue_symmetries" in group:
                        ac_sym = np.asarray(group["axis_continue_symmetries"][:], dtype=np.float32)
                        if ac_sym.size > 0:
                            axis_continue_symmetries = torch.from_numpy(ac_sym)
                    if "axis_discrete_symmetries" in group:
                        ad_sym = np.asarray(group["axis_discrete_symmetries"][:], dtype=np.float32)
                        if ad_sym.size > 0:
                            axis_discrete_symmetries = torch.from_numpy(ad_sym)

        (
            idx_trans,
            points,
            planar_symmetries,
            axis_continue_symmetries,
            axis_discrete_symmetries,
        ) = self.transform(
            idx,
            points,
            planar_symmetries,
            axis_continue_symmetries,
            axis_discrete_symmetries,
        )

        points = points.float()
        if planar_symmetries is not None:
            planar_symmetries = planar_symmetries.float()

        if self.return_dict:
            return {
                "shape_id": shape_id,
                "idx": idx_trans,
                "points": points,
                "planar_symmetries": planar_symmetries,
            }

        transform_used = copy.deepcopy(self.transform)
        return SymDatasetItem(
            shape_id,
            idx_trans,
            points,
            planar_symmetries,
            axis_continue_symmetries,
            axis_discrete_symmetries,
            transform_used,
        )


def collate_dict_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate fast dict items into contiguous pinned-memory-ready tensors."""
    points = torch.stack([it["points"] for it in items], dim=0)  # (B, N, 3)
    shape_ids = [it["shape_id"] for it in items]

    gt_list = [it["planar_symmetries"] for it in items]
    k_max = max((0 if (g is None or g.shape[0] == 0) else int(g.shape[0])) for g in gt_list)
    B = len(items)
    planar_padded = torch.zeros((B, k_max, 6), dtype=torch.float32)
    planar_mask = torch.zeros((B, k_max), dtype=torch.bool)
    for b, g in enumerate(gt_list):
        if g is not None and g.shape[0] > 0:
            k = int(g.shape[0])
            planar_padded[b, :k] = g[:, :6]
            planar_mask[b, :k] = True

    return {
        "shape_ids": shape_ids,
        "points": points,
        "planar_symmetries": planar_padded,
        "planar_mask": planar_mask,
    }
