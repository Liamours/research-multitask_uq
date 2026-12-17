import torch

from nnunetv2.training.nnUNetTrainer.checkpointing import SaveLatestEveryEpochMixin
from nnunetv2.training.nnUNetTrainer.cv_settings import env_int, seed_everything
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMultiTask import nnUNetTrainerMultiTask


class nnUNetTrainerMultiTask_100epochs(SaveLatestEveryEpochMixin, nnUNetTrainerMultiTask):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        # Environment overrides are used by the cross-validation queue and its smoke tests (cv_settings.py).
        self.num_epochs = env_int("WBBS_EPOCHS") or 100
        self.num_iterations_per_epoch = env_int("WBBS_ITERS") or self.num_iterations_per_epoch
        self.num_val_iterations_per_epoch = env_int("WBBS_VAL_ITERS") or self.num_val_iterations_per_epoch

    def initialize(self):
        seed = env_int("WBBS_SEED")
        if seed is not None:
            seed_everything(seed)
        super().initialize()
        self.print_to_log_file(f"[seed] {seed if seed is not None else 'not set'}, epochs {self.num_epochs}, "
                               f"iterations {self.num_iterations_per_epoch}/{self.num_val_iterations_per_epoch}")
