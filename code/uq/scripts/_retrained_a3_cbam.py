"""Registers the retrained CBAM-multidecoder checkpoint, without editing any frozen file.

`a3_dual_decoder_cbam` (nnU-Net + CBAM, multi-task-decoder) collapsed during its original training:
near-zero predicted malignant regions, degenerate downstream numbers everywhere it appears. A retrain
fixes it (`output/evaluations/retraining_variance/summary.md`: anterior malignant Dice 0.2245 ->
0.5990, predicted malignant regions 0 -> 355 against 353 ground truth), but that file only ran basic
Dice/sensitivity scoring. This module lets every other analysis script in this batch pick the
retrained checkpoint up as an ordinary model name.

**Registry identity vs. loader identity.** `registry.py`'s nine-model tuple already names this slot
`nnunetcbam_multidecoder` (the 2026-08-25 naming convention), the same name every comparison/figure
script uses to read `output/wbbs_filtering/nnunetcbam_multidecoder/...`. But `nnunet_wbbs.py` is
frozen ("verified against real checkpoints, do not edit", `context/general/session-coordination.md`),
and its own six native specs still serve the *original*, collapsed checkpoint under its own separate
technical name, `a3_dual_decoder_cbam` (kept there for the before/after retraining comparison, not
renamed alongside the rest since it is not one of the nine canonical models). `RETRAINED_NAME` below
reuses exactly the label the `experiments` lane already picked in
`retraining_variance/wbbs_scores/retrain_a3_dual_decoder_cbam.json` for the checkpoint's own on-disk
provenance, but the constant this module exports for callers to pass around is `registry.py`'s
`nnunetcbam_multidecoder` — this is what closes the gap between the two.

**How it reaches the loader without touching a frozen file.** `nnunet_wbbs.py` and `backend.py` are
both frozen. Neither needs editing: `WBBSModelSpec` is a public dataclass, so a new instance for the
retrained checkpoint can be constructed without touching the file that defines it. What the frozen
loader lacks is a way to *find* that instance under the registry's name: `get_wbbs_model_spec` does a
dict lookup against six hardcoded names (none spelled `nnunetcbam_multidecoder`), and
`default_wbbs_model_specs` returns exactly those six. Both are monkeypatched here, at runtime only, to
also resolve the new name — every call for one of the original six names is delegated unchanged to the
original function, so nothing about existing resolution behaviour changes for any name already in use.

`backend.py`'s `_bone_capable_names()` does `from wbbs_lguq.integrations.nnunet_wbbs import
default_wbbs_model_specs` *inside* the function body, so it re-resolves the module attribute on every
call rather than caching an import-time reference — the patch below is picked up automatically, and
the retrained model is treated as bone-capable, matching the original `a3_dual_decoder_cbam`.

Import this module before calling `resolve_lesion_model`/`resolve_bone_model` with
`RETRAINED_NAME`:

    import _retrained_a3_cbam  # noqa: F401  (side effect: patches the registry)
    from wbbs_lguq.integrations.backend import resolve_lesion_model
    resolved = resolve_lesion_model("nnunet", _retrained_a3_cbam.RETRAINED_NAME, view="anterior",
                                    lesion_target="malignant", device=device)
"""
from __future__ import annotations

RETRAINED_NAME = "nnunetcbam_multidecoder"
RETRAINED_TRAINER = "nnUNetTrainerMultiTask_100epochs__nnUNetPlansA3DDCBAM_R1__2d"
RETRAINED_PROSE = "nnU-Net + CBAM, multi-task-decoder (retrained)"

# Already applied in scoring_run.py's GRADIENT_TARGETS under this same name: identical to the
# existing ("nnunet", "a3_dual_decoder_cbam") entry, since the topology and gradient-target layer
# name are unchanged by retraining, only the weights differ.
SCORING_RUN_GRADIENT_TARGET = "lesion_decoder.block_6"


def _install() -> None:
    from wbbs_lguq.integrations import nnunet_wbbs

    if getattr(nnunet_wbbs, "_retrained_a3_cbam_patched", False):
        return  # idempotent: re-importing this module in the same process is a no-op

    original_default_specs = nnunet_wbbs.default_wbbs_model_specs
    original_get_spec = nnunet_wbbs.get_wbbs_model_spec

    retrained_spec = nnunet_wbbs.WBBSModelSpec(
        name=RETRAINED_NAME,
        topology="dual_decoder",
        uses_cbam=True,
        dataset_name="Dataset260_BS80KLesionBoneMT",
        trainer_name=RETRAINED_TRAINER,
    )

    def patched_default_specs(results_root=nnunet_wbbs.DEFAULT_NNUNET_RESULTS_ROOT):
        specs = original_default_specs(results_root)
        if results_root == nnunet_wbbs.DEFAULT_NNUNET_RESULTS_ROOT:
            # A custom results_root points at a different checkpoint tree; the retrained checkpoint
            # only exists under the default one, so it is not appended in that case.
            spec = retrained_spec
        else:
            return specs
        return specs + (spec,)

    def patched_get_spec(name, results_root=nnunet_wbbs.DEFAULT_NNUNET_RESULTS_ROOT):
        if name == RETRAINED_NAME and results_root == nnunet_wbbs.DEFAULT_NNUNET_RESULTS_ROOT:
            return retrained_spec
        return original_get_spec(name, results_root)

    # `nnunet_wbbs` is re-exported, as the same function *objects* bound at each module's own
    # import time, from three places: `wbbs_lguq.integrations.__init__`, and `wbbs_lguq.__init__`
    # itself, in addition to the submodule. A script that writes `from wbbs_lguq.integrations import
    # get_wbbs_model_spec` (or `from wbbs_lguq import get_wbbs_model_spec`) at its own top level
    # binds a local name to whichever function object occupied that attribute at import time — if
    # that import happened before this patch ran, the local name stays bound to the ORIGINAL,
    # unpatched function forever, even though `nnunet_wbbs.get_wbbs_model_spec` itself is patched.
    # `backend.py`'s `resolve_lesion_model`/`resolve_bone_model` are unaffected (they re-import
    # inside the function body on every call, confirmed by reading `_resolve_nnunet`), but a script
    # importing either name directly is not. Patch all three locations with the same two wrapped
    # functions so it does not matter which import spelling a script uses, or in what order.
    import wbbs_lguq
    import wbbs_lguq.integrations as integrations_package

    for module in (nnunet_wbbs, integrations_package, wbbs_lguq):
        module.default_wbbs_model_specs = patched_default_specs
        module.get_wbbs_model_spec = patched_get_spec
    nnunet_wbbs._retrained_a3_cbam_patched = True


_install()
