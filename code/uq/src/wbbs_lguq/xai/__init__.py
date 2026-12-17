"""XAI interpretability: qualitative saliency methods, separate from UQ (wbbs_lguq.lguq/.pguq).

Not scored against ground truth, not part of the UQ method comparison (nine_model_comparison.py /
fission_point_comparison.py). See scripts/analysis/run_xai_saliency.py for the CLI.
"""
from wbbs_lguq.xai.attention import attention_entropy, enable_eager_attention, verify_kernel_swap
from wbbs_lguq.xai.gradcam import grad_cam, grad_cam_plusplus
from wbbs_lguq.xai.gradients import input_gradient, integrated_gradients, smoothgrad
from wbbs_lguq.xai.occlusion import occlusion_sensitivity

__all__ = [
    "attention_entropy",
    "enable_eager_attention",
    "grad_cam",
    "grad_cam_plusplus",
    "input_gradient",
    "integrated_gradients",
    "occlusion_sensitivity",
    "smoothgrad",
    "verify_kernel_swap",
]
