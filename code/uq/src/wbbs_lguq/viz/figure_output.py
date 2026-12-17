"""Where a figure is written, and the manifest that records what went into the paper.

Three tiers under `output/figures/`, split by audience rather than by topic:

- `manuscript/`   the confirmed list in `context/general/figure-standard.md` section 6a
- `supplementary/` the same figure at another view or lesion class
- `candidates/`   built to the standard, no place in the confirmed list yet

Anything under `output/visualizations/` is a working artefact with no standard enforced, and the
paper never cites it.

Filenames follow `<subject>__<model>__<condition>`, double underscore between fields and single
within. Fields that do not apply are dropped. Registry names are globally unique across backends by
construction (`registry.py`), so the model field is just the registry name. Registry names are fine
in a filename. The standard's rule 5 bans them from text rendered inside the image, which a filename
is not.

Two scripts used to write `coverage_<view>_<class>.png` to the same path with different canvas sizes,
2794 against 3333 pixels wide, so whichever ran last decided what the manuscript placed. Routing
every write through `figure_path` and validating the manifest is what stops that recurring.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from wbbs_lguq.paths import (
    FIGURES, FIGURES_CANDIDATES, FIGURES_MANUSCRIPT, FIGURES_SUPPLEMENTARY, FIGURE_MANIFEST,
    MANUSCRIPT,
)

__all__ = ["Tier", "CONFIRMED", "PLACED_WIDTH", "MAIN_TEX", "figure_number", "figure_numbers",
           "figure_path", "tier_of", "write_manifest", "validate_manifest"]

Tier = Literal["manuscript", "supplementary", "candidates"]

_TIER_ROOT: dict[str, Path] = {
    "manuscript": FIGURES_MANUSCRIPT,
    "supplementary": FIGURES_SUPPLEMENTARY,
    "candidates": FIGURES_CANDIDATES,
}

MAIN_TEX = MANUSCRIPT / "main.tex"

# Stems confirmed for the manuscript. Section 6a of the figure standard is the authority.
#
# No figure number is stored here. A number stored anywhere outside `main.tex` itself is a value
# that has to be manually kept in sync with the document, and it drifted twice: `architecture_topologies`
# was recorded as figure 1 when a later insertion had made it figure 4, and
# `ece_by_region_heatmap__anterior_malignant` was recorded as figure 2 when it was actually figure 8.
# `figure_number()` below derives the real number on demand by counting `\includegraphics` calls in
# `main.tex` in document order, the same order LaTeX itself numbers by, so there is nothing left to
# fall out of sync.
#
# `embedding__nnunet_a2_dual_head`, `coverage__anterior_malignant`,
# `reliability__nnunet_a2_dual_head__anterior_malignant`, and `error_retention__anterior_malignant`
# were removed from this set and moved to `supplementary/` on 2026-08-18: `main.tex` no longer cites
# any of the four, confirmed by grep, and each one's sibling conditions already lived in
# `supplementary/`, so the four rejoin their own condition family rather than sitting orphaned in
# `manuscript/` with no figure number.
CONFIRMED: frozenset[str] = frozenset({
    "architecture_topologies",
    "ece_by_region_heatmap__anterior_malignant",
})

# Figures brought in from elsewhere rather than produced by a script here. They cannot be rebuilt, so
# the manifest records where each came from; without that the provenance lives only in the source
# folder and is lost the moment that folder moves.
#
# All five now have a regenerated replacement built from the source data, named in `superseded_by`.
# The imports are kept under a `proposal_` prefix rather than deleted, because they are the project
# owner's own work and the replacements are the ones that have to prove themselves first.
_PROPOSAL = r"results/figures"

IMPORTED: dict[str, dict[str, str]] = {
    "proposal_dataset_examples": {
        "file": "candidates/proposal_dataset_examples.jpg",
        "source": rf"{_PROPOSAL}\dataset_examples.jpg",
        "origin": "drawn by the project owner for the proposal, 2026-05-24",
        "subject": "sample views from BS-80K, IICSUNA-582, LIBS-160K and SynthWBS-1K",
        "superseded_by": "dataset_examples",
    },
    "proposal_lesion_pseudo_label_example": {
        "file": "candidates/proposal_lesion_pseudo_label_example.jpg",
        "source": rf"{_PROPOSAL}\lesion_pseudo_label_example.jpg",
        "origin": "drawn by the project owner for the proposal, 2026-05-24",
        "subject": "generated lesion masks over raw views",
        "superseded_by": "lesion_label_example",
    },
    "proposal_bone_region_pseudo_label_example": {
        "file": "candidates/proposal_bone_region_pseudo_label_example.jpg",
        "source": rf"{_PROPOSAL}\bone_region_pseudo_label_example.jpg",
        "origin": "drawn by the project owner for the proposal, 2026-05-24",
        "subject": "bone-region masks over raw views, in the preprocessed palette",
        "superseded_by": "bone_region_example__anterior",
    },
    "proposal_bounding_box_to_lesion_mask": {
        "file": "candidates/proposal_bounding_box_to_lesion_mask.jpg",
        "source": rf"{_PROPOSAL}\bb_to_lesion_pseudo_mask.jpg",
        "origin": "drawn by the project owner for the proposal, 2026-05-24",
        "subject": "bounding box converted to a lesion mask",
        "superseded_by": "bounding_box_to_mask__anterior",
    },
    "proposal_lguq_example": {
        "file": "candidates/proposal_lguq_example.jpg",
        "source": rf"{_PROPOSAL}\general - lguq_example.jpg",
        "origin": "drawn by the project owner for the proposal, 2026-06-28",
        "subject": "worked local-gradient uncertainty example",
        "superseded_by": "local_gradient_uncertainty_example",
    },
}

# Fraction of text width the figure is placed at. A figure is built at this fraction so it is placed
# without further scaling; scaling would drop its text below the 6 pt floor.
PLACED_WIDTH: dict[str, float] = {
    "architecture_topologies": 1.0,
    "ece_by_region_heatmap__anterior_malignant": 0.92,
}


_INCLUDEGRAPHICS = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def figure_numbers() -> dict[str, int]:
    """Every cited stem's manuscript figure number, derived fresh from `main.tex` in document order.

    LaTeX numbers figures by the order their `\\includegraphics` calls appear in the source, so
    counting the same calls in the same order reproduces the same numbers without maintaining a
    second copy anywhere. Comment lines (a `%` before the call, ignoring leading whitespace) do not
    count, matching what LaTeX itself would skip.
    """
    if not MAIN_TEX.is_file():
        return {}
    numbers: dict[str, int] = {}
    count = 0
    for line in MAIN_TEX.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("%"):
            continue
        match = _INCLUDEGRAPHICS.search(line)
        if not match:
            continue
        count += 1
        stem = Path(match.group(1)).stem
        numbers[stem] = count
    return numbers


def figure_number(stem: str) -> int | None:
    """One stem's manuscript figure number, or None if `main.tex` does not cite it."""
    return figure_numbers().get(stem)


def tier_of(stem: str) -> Tier:
    """Manuscript when the stem is in the confirmed list, supplementary otherwise.

    Candidates are never inferred: a figure with no confirmed sibling is a deliberate choice by its
    author, so its script passes the tier explicitly.
    """
    return "manuscript" if stem in CONFIRMED else "supplementary"


def figure_path(stem: str, tier: Tier | None = None) -> Path:
    """Destination for one figure, without a suffix. `save_figure` adds the .pdf and .png."""
    resolved = tier or tier_of(stem)
    if resolved not in _TIER_ROOT:
        raise ValueError(f"Unknown tier {resolved!r}. Known: {sorted(_TIER_ROOT)}")
    root = _TIER_ROOT[resolved]
    root.mkdir(parents=True, exist_ok=True)
    return root / stem


def write_manifest() -> Path:
    """Record every figure now on disk, so the tier and placed width are checkable.

    Written from what exists rather than from what should exist, so a stale entry shows up as a
    validation failure instead of being silently carried forward.

    Carries no figure number: a number written here would be exactly the kind of value that drifts
    out of sync with `main.tex` the moment a figure is added, removed, or reordered, which is what
    happened twice before this was removed. `figure_number()` derives it fresh from `main.tex`
    whenever one is actually needed, so there is nothing here to fall stale.
    """
    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN

    entries = []
    for tier in ("manuscript", "supplementary", "candidates"):
        root = _TIER_ROOT[tier]
        if not root.is_dir():
            continue
        for pdf in sorted(root.glob("*.pdf")):
            stem = pdf.stem
            entries.append({
                "stem": stem,
                "tier": tier,
                "placed_width": PLACED_WIDTH.get(stem),
                "pdf": str(pdf.relative_to(FIGURES)).replace("\\", "/"),
                "png": str(pdf.with_suffix(".png").relative_to(FIGURES)).replace("\\", "/"),
                "png_present": pdf.with_suffix(".png").is_file(),
            })
    FIGURE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    # The text width the set was built against. Recorded so a later change to the document class is
    # caught by validation rather than by noticing mixed widths in the compiled PDF.
    imported = [dict(record, stem=stem, present=(FIGURES / record["file"]).is_file())
                for stem, record in sorted(IMPORTED.items())]
    payload = {"text_width_in": TEXT_WIDTH_IN, "figures": entries, "imported": imported}
    FIGURE_MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return FIGURE_MANIFEST


def validate_manifest() -> list[str]:
    """Return the problems found. An empty list means the manifest and the disk agree."""
    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN

    if not FIGURE_MANIFEST.is_file():
        return [f"no manifest at {FIGURE_MANIFEST}"]

    manifest = json.loads(FIGURE_MANIFEST.read_text(encoding="utf-8"))
    entries = manifest["figures"]
    problems = []

    built_at = manifest.get("text_width_in")
    if built_at is not None and abs(built_at - TEXT_WIDTH_IN) > 1e-6:
        problems.append(
            f"figures were built at {built_at} in text width, TEXT_WIDTH_IN is now {TEXT_WIDTH_IN}; "
            "rebuild the set or the placed widths no longer hold"
        )

    numbers = figure_numbers()          # fresh from main.tex, never read from the manifest itself
    for entry in entries:
        for kind in ("pdf", "png"):
            if not (FIGURES / entry[kind]).is_file():
                problems.append(f"{entry['stem']}: {kind} missing at {entry[kind]}")
        if entry["tier"] == "manuscript":
            if entry["stem"] not in numbers:
                problems.append(f"{entry['stem']}: in manuscript/ but not cited by "
                                f"\\includegraphics in {MAIN_TEX.name}")
            if entry["placed_width"] is None:
                problems.append(f"{entry['stem']}: in manuscript/ but has no placed width")

    listed = {entry["stem"] for entry in entries if entry["tier"] == "manuscript"}
    for stem in CONFIRMED:
        if stem not in listed:
            problems.append(f"{stem}: confirmed for the manuscript but not in manuscript/")
    for stem in numbers:
        if stem not in CONFIRMED:
            problems.append(f"{stem}: cited by \\includegraphics in {MAIN_TEX.name} as figure "
                            f"{numbers[stem]} but not in CONFIRMED")

    built = {entry["stem"] for entry in entries}
    for stem, record in IMPORTED.items():
        if not (FIGURES / record["file"]).is_file():
            problems.append(f"{stem}: imported figure missing at {record['file']}")
        replacement = record.get("superseded_by")
        if replacement and replacement not in built:
            problems.append(f"{stem}: names {replacement} as its replacement, which is not built")
    return problems
