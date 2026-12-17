"""Unified evaluation package ("El Juez") for 3D reflection symmetry detection."""

from src.metrics.core import (
    DEFAULT_EXCLUDED_CATEGORIES,
    ShapeEvalRecord,
    aggregate_group,
    aggregate_results,
    compute_bbox_diagonal,
    evaluate_shape,
    parse_shape_metadata,
)
from src.metrics.postprocess import (
    PostprocessConfig,
    consolidate_candidates_dbscan,
    consolidate_candidates_none,
    consolidate_candidates_slot_agg_nms,
)

__all__ = [
    "DEFAULT_EXCLUDED_CATEGORIES",
    "PostprocessConfig",
    "ShapeEvalRecord",
    "aggregate_group",
    "aggregate_results",
    "compute_bbox_diagonal",
    "consolidate_candidates_dbscan",
    "consolidate_candidates_none",
    "consolidate_candidates_slot_agg_nms",
    "evaluate_shape",
    "parse_shape_metadata",
]
