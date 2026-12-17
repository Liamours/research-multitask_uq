"""Control of the warm-start comparison: the single-task CBAM trained 100 more epochs.

MAUF-Net starts from the single-task CBAM of its fold and then trains 100 epochs, so it sees 200 epochs of lesion training against 100 for the
single-task model. This trainer gives the single-task CBAM the same 100 extra epochs (all weights restored from its own final checkpoint, a fresh
optimizer and schedule), so a difference to MAUF-Net cannot come from the extra training alone.
"""
import torch

from nnunetv2.training.nnUNetTrainer.cv_settings import single_task_checkpoint
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMultiTask_100epochs import nnUNetTrainerMultiTask_100epochs


class nnUNetTrainerMultiTaskCBAMContinue_100epochs(nnUNetTrainerMultiTask_100epochs):
    def initialize(self):
        super().initialize()
        checkpoint = single_task_checkpoint(self.fold)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Control source checkpoint not found: {checkpoint}")
        saved = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.network.load_state_dict(saved["network_weights"], strict=True)
        self.print_to_log_file(f"[continue] all weights restored from {checkpoint}")
