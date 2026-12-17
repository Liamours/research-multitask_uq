import unittest
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.models.adapters import (
    AdapterResolutionError,
    SegFormerAdapter,
    UNetAdapter,
    UNetCBAMAdapter,
    auto_select_adapter,
)

from tests.test_support import TinySegFormer, TinyUNet, TinyUNetCBAM


class AdapterTests(unittest.TestCase):
    def test_unet_adapter_exposes_decoder_blocks(self) -> None:
        adapter = UNetAdapter(TinyUNet())
        self.assertEqual(
            adapter.target_names(),
            ["decoder.block_0", "decoder.block_1", "segmentation_head"],
        )

    def test_cbam_adapter_uses_same_decoder_contract(self) -> None:
        adapter = UNetCBAMAdapter(TinyUNetCBAM())
        self.assertEqual(
            adapter.target_names(),
            [
                "decoder.block_0",
                "decoder.block_1",
                "segmentation_head",
                "decoder.cbam_0",
                "decoder.cbam_1",
            ],
        )

    def test_segformer_adapter_exposes_decode_head_targets(self) -> None:
        adapter = SegFormerAdapter(TinySegFormer())
        self.assertEqual(
            adapter.target_names(),
            ["decode_head.fusion_0", "decode_head.fusion_1", "decode_head.classifier"],
        )

    def test_invalid_target_raises(self) -> None:
        adapter = UNetAdapter(TinyUNet())
        with self.assertRaises(AdapterResolutionError):
            adapter.target_parameters("decoder.block_99")

    def test_adapter_accepts_logits_attribute_output(self) -> None:
        class StructuredOutputUNet(TinyUNet):
            def forward(self, image: torch.Tensor) -> SimpleNamespace:
                return SimpleNamespace(logits=super().forward(image))

        logits = UNetAdapter(StructuredOutputUNet()).forward(torch.zeros(1, 1, 16, 16))
        self.assertEqual(tuple(logits.shape), (1, 2, 16, 16))

    def test_unet_adapter_supports_nested_decoder_blocks(self) -> None:
        class NestedDecoderUNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.decoder = nn.Module()
                self.decoder.blocks = nn.ModuleList([nn.Conv2d(1, 2, kernel_size=1)])
                self.segmentation_head = nn.Conv2d(2, 2, kernel_size=1)

            def forward(self, image: torch.Tensor) -> torch.Tensor:
                return self.segmentation_head(self.decoder.blocks[0](image))

        adapter = auto_select_adapter(NestedDecoderUNet())
        self.assertIsInstance(adapter, UNetAdapter)
        self.assertEqual(adapter.target_names(), ["decoder.block_0", "segmentation_head"])

    def test_adapter_accepts_mapping_logits_output(self) -> None:
        class MappingOutputUNet(TinyUNet):
            def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
                return {"logits": super().forward(image)}

        logits = UNetAdapter(MappingOutputUNet()).forward(torch.zeros(1, 1, 16, 16))
        self.assertEqual(tuple(logits.shape), (1, 2, 16, 16))

    def test_segformer_adapter_supports_linear_c_and_linear_pred(self) -> None:
        class LinearCHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear_c = nn.ModuleList([nn.Conv2d(1, 2, kernel_size=1)])
                self.linear_fuse = nn.Conv2d(2, 2, kernel_size=1)
                self.linear_pred = nn.Conv2d(2, 2, kernel_size=1)

            def forward(self, image: torch.Tensor) -> torch.Tensor:
                return self.linear_pred(self.linear_fuse(self.linear_c[0](image)))

        class LinearCSegFormer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.decode_head = LinearCHead()

            def forward(self, image: torch.Tensor) -> torch.Tensor:
                return self.decode_head(image)

        adapter = SegFormerAdapter(LinearCSegFormer())
        self.assertEqual(
            adapter.target_names(),
            ["decode_head.linear_c_0", "decode_head.linear_fuse", "decode_head.linear_pred"],
        )


if __name__ == "__main__":
    unittest.main()
