"""Single-run MAUF-Net patch and hotspot loss ablations on the original BS-80K manifest."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[2]
_CODE_DIR = str(Path(__file__).resolve().parents[1])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
from paths_bridge import load_paths, resolve_path  # noqa: E402

PATHS = load_paths(start=Path(__file__).resolve())
ROOT = PATHS["root"]
for folder in (EXP / "code/baselines/src", EXP / "code/nnunetv2_multitask", EXP / "code/uq/src", PATHS["repositories"] / "draft_writing/scripts"):
    sys.path.insert(0, str(folder))

DATA = "Dataset260_BS80KLesionBoneMT"
PLAN = "nnUNetPlansMultiTaskDualDecoderCBAMPostNorm"
MANIFEST = resolve_path("datasets/zenodo_record/bs80k_hotspot_and_skeleton_masks/manifest.csv", PATHS)
PRE = resolve_path("datasets/nnunet/nnUNet_preprocessed", PATHS)
ARMS = {"A": (256, False), "B": (896, True), "C": (256, True)}
SEED = 42


def original_split(manifest):
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == "8977684d4a6edf3f7a9733d875bfd7e68e8e1444b049da3832d6f55daa6b49b2"
    with manifest.open() as f:
        rows = [r for r in csv.DictReader(f) if r["mask_set"] == "skeleton_masks"]
    groups = [sorted({f"bs80k_{int(r['patient_id'].split('_')[1]):04d}" for r in rows if r["split"] == k})
              for k in ("train", "validation", "test")]
    assert list(map(len, groups)) == [2340, 292, 293] and len(set().union(*groups)) == 2925
    return groups


def settings(arm):
    height, alternative = ARMS[arm]
    plans = json.loads((PRE / DATA / (PLAN + ".json")).read_text())
    cfg = plans["configurations"]["2d"]
    assert cfg["patch_size"] == [896, 256] and cfg["batch_size"] == 4
    cfg["patch_size"] = [height, 256]
    return plans, alternative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--warm", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pth"
    plans, alternative = settings(args.arm)
    train, val, test = original_split(MANIFEST)
    preprocessed = PRE / DATA / plans["configurations"]["2d"]["data_identifier"]
    assert {p.stem for p in preprocessed.glob("*.pkl")} == set(train + val + test)
    split = [{"train": train, "val": val}]
    # Keep the repository's cross-validation file untouched. Only write our isolated Colab copy.
    split_file = PRE / DATA / "splits_final.json"
    if split_file.exists() and json.loads(split_file.read_text()) != split:
        raise RuntimeError("Use a fresh extraction without CV splits_final.json")
    split_file.write_text(json.dumps(split))
    (out / "patients.json").write_text(json.dumps(dict(train=train, validation=val, test=test)))
    os.environ.update(nnUNet_raw=str(ROOT / "datasets/nnunet/nnUNet_raw"), nnUNet_preprocessed=str(PRE),
                      nnUNet_results=str(out / "nnUNet"), WBBS_WARM_START_PATH=str(args.warm.resolve()),
                      WBBS_SEED=str(SEED), WBBS_EPOCHS="100", WBBS_ITERS="250", WBBS_VAL_ITERS="50",
                      nnUNet_compile="false", nnUNet_n_proc_DA="0")
    import torch
    import random
    import numpy as np
    from bs80k_baselines.losses import BoneSegnetLoss
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMultiTaskDualDecoderCBAMWarmStart_100epochs import (
        nnUNetTrainerMultiTaskDualDecoderCBAMWarmStart_100epochs as Original)
    from nnunetv2.training.nnUNetTrainer.cv_settings import seed_everything

    class HotspotLoss(BoneSegnetLoss):
        def forward(self, logits, target):
            # Binary log odds preserve each MAUF-Net softmax probability and its background gradient.
            bg, benign, malignant = logits.float().unbind(1)
            odds = torch.stack((benign - torch.logaddexp(bg, malignant),
                                malignant - torch.logaddexp(bg, benign)), dim=1)
            return super().forward(odds, target[:, 0])

    class AblationTrainer(Original):
        def _build_loss(self):
            loss = super()._build_loss()
            if alternative:
                loss.task_losses["lesion"] = HotspotLoss().to(self.device)
            return loss

        def save_checkpoint(self, filename):
            name = Path(filename).name
            path = out / ("best.pth" if name == "checkpoint_best.pth" else "last.pth")
            tmp = path.with_suffix(".tmp")
            # The every-epoch mixin calls after increment. The parent saves current_epoch+1.
            after = name == "checkpoint_latest.pth"
            if after:
                self.current_epoch -= 1
            try:
                super().save_checkpoint(str(tmp))
                tmp.replace(path)
            finally:
                if after:
                    self.current_epoch += 1

        def on_train_start(self):
            super().on_train_start()
            self.logger.plot_progress_png = lambda *args: None
            if last.is_file() and (out / "rng.pt").is_file():
                rng = torch.load(out / "rng.pt", map_location="cpu", weights_only=False)
                if rng["epoch"] == self.current_epoch:
                    random.setstate(rng["python"])
                    np.random.set_state(rng["numpy"])
                    torch.set_rng_state(rng["torch"])
                    torch.cuda.set_rng_state(rng["cuda"])

        def on_epoch_end(self):
            super().on_epoch_end()
            torch.save(dict(epoch=self.current_epoch, python=random.getstate(), numpy=np.random.get_state(),
                            torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), out / "rng.tmp")
            (out / "rng.tmp").replace(out / "rng.pt")
            log = self.logger.local_logger.my_fantastic_logging
            fields = ["train_losses", "val_losses", "mean_fg_dice", "ema_fg_dice",
                      "mean_fg_dice__lesion", "mean_fg_dice__bone"]
            with (out / "log.tmp").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", *fields])
                for i in range(self.current_epoch):
                    writer.writerow([i + 1, *[float(log[k][i]) for k in fields]])
            (out / "log.tmp").replace(out / "log.csv")
            print("Finished epoch", self.current_epoch, "best EMA", self._best_ema, flush=True)

    seed_everything(SEED)
    source = torch.load(args.warm, map_location="cpu", weights_only=False)
    assert source["current_epoch"] == 100 and source["trainer_name"] == "nnUNetTrainerMultiTask_100epochs"
    del source
    info = dict(arm=args.arm, patch=plans["configurations"]["2d"]["patch_size"], seed=SEED,
                loss="bone_segnet_softmax" if alternative else "original", epochs=100, batch_size=4,
                train_iterations=250, val_iterations=50, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                warm_sha256=hashlib.sha256(args.warm.read_bytes()).hexdigest(),
                manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    print(info, flush=True)
    (out / "settings.json").write_text(json.dumps(info, indent=2))
    plans["continue_training"] = last.is_file()
    trainer = AblationTrainer(plans, "2d", 0, json.loads((PRE / DATA / "dataset.json").read_text()))
    assert trainer.task_loss_weights == {"lesion": 0.8, "bone": 0.2}
    trainer.save_every = 101
    if last.is_file():
        trainer.load_checkpoint(str(last))
    if trainer.current_epoch < 100:
        trainer.run_training()
    else:
        trainer.initialize() if not trainer.was_initialized else None
    best = torch.load(out / "best.pth", map_location="cpu", weights_only=False)
    trainer.network.load_state_dict(best["network_weights"])
    trainer.set_deep_supervision_enabled(False)
    trainer.network.eval()
    from mauf_ablation_metrics import evaluate
    evaluate(trainer.network, out, best["current_epoch"])


if __name__ == "__main__":
    main()
