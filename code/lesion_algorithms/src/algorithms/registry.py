from __future__ import annotations

from .thresholding import (
    adaptive_gaussian,
    full_bbox,
    grabcut_seeded_context,
    otsu,
    otsu_morphology_guarded_smooth,
    otsu_morph,
    percentile,
    random_walker_seeded,
    triangle,
    watershed_distance,
)

ALGORITHMS = {
    "full_bbox": full_bbox,
    "otsu": otsu,
    "adaptive_gaussian": adaptive_gaussian,
    "grabcut_seeded_context": grabcut_seeded_context,
    "otsu_morph": otsu_morph,
    "otsu_morphology-guarded_smooth": otsu_morphology_guarded_smooth,
    "otsu_morphology_guarded_smooth": otsu_morphology_guarded_smooth,
    "random_walker_seeded": random_walker_seeded,
    "watershed_distance": watershed_distance,
    "triangle": triangle,
    "percentile": percentile,
}
