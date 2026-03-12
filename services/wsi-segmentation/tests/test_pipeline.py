"""
Unit tests for the WSI segmentation pipeline.

Uses pytest + unittest.mock to avoid needing real WSI files or a model.
"""

from __future__ import annotations


from unittest.mock import MagicMock, patch

import numpy as np

import pytest


class TestPipelineConfig:

    def test_load_valid_config(self, tmp_path):

        from core.config import PipelineConfig

        yaml_text = """
model:
  path: "models/model.pt"
  device: "cpu"
wsi:
  patch_size: 512
  overlap: 64
"""

        cfg_file = tmp_path / "test.yaml"

        cfg_file.write_text(yaml_text)

        cfg = PipelineConfig.from_yaml(cfg_file)

        assert cfg.model.device == "cpu"

        assert cfg.wsi.patch_size == 512

    def test_invalid_overlap_raises(self, tmp_path):

        from pydantic import ValidationError

        from core.config import WSIConfig

        with pytest.raises(ValidationError):

            WSIConfig(patch_size=512, overlap=300)

    def test_threshold_bounds(self):

        from pydantic import ValidationError

        from core.config import ModelConfig

        with pytest.raises(ValidationError):

            ModelConfig(path="x.pt", threshold=1.5)


class TestTissueMask:

    def test_white_background_is_rejected(self):

        from reader.tiler import TissueMask

        white = np.full((512, 512, 3), 240, dtype=np.uint8)

        mask = TissueMask(white, thumbnail_downsample=1.0)

        ratio = mask.tissue_ratio(0, 0, 512, 512)

        assert ratio < 0.1, "White background should have very low tissue ratio"

    def test_pink_tissue_is_detected(self):

        from reader.tiler import TissueMask

        img = np.full((512, 512, 3), 240, dtype=np.uint8)

        img[100:400, 100:400] = [210, 130, 160]

        mask = TissueMask(img, thumbnail_downsample=1.0)

        ratio = mask.tissue_ratio(100, 100, 300, 300)

        assert ratio > 0.5, "Pink region should be detected as tissue"

    def test_out_of_bounds_coords(self):

        from reader.tiler import TissueMask

        img = np.full((100, 100, 3), 200, dtype=np.uint8)

        mask = TissueMask(img, thumbnail_downsample=1.0)

        ratio = mask.tissue_ratio(90000, 90000, 512, 512)

        assert ratio == 0.0


class TestGaussianWeightMap:

    def test_center_higher_than_edges(self):

        from writer.stitcher import _gaussian_weight_map

        w = _gaussian_weight_map(64)

        center = w[32, 32]

        corner = w[0, 0]

        assert center > corner

    def test_shape(self):

        from writer.stitcher import _gaussian_weight_map

        w = _gaussian_weight_map(128)

        assert w.shape == (128, 128)


class TestMaskStitcher:

    def _make_mock_tiler(self, slide_w=2048, slide_h=2048, patch_size=512):
        """Build a minimal mock PatchTiler."""

        tiler = MagicMock()

        tiler.patch_size = patch_size

        tiler.slide_w = slide_w

        tiler.slide_h = slide_h

        tiler.level = 0

        tiler.extra_ds = 1.0

        tiler.n_cols = slide_w // (patch_size - 64)

        tiler.n_rows = slide_h // (patch_size - 64)

        tiler.reader.info.level_downsamples = (1.0,)

        return tiler

    def test_canvas_size(self):

        from writer.stitcher import MaskStitcher

        tiler = self._make_mock_tiler(2048, 1024, 512)

        stitcher = MaskStitcher(tiler, downsample_factor=1)

        assert stitcher._mask_w == 2048

        assert stitcher._mask_h == 1024

    def test_add_and_retrieve_patch(self):

        from writer.stitcher import MaskStitcher

        from reader.tiler import PatchMeta

        tiler = self._make_mock_tiler()

        stitcher = MaskStitcher(
            tiler, downsample_factor=1, use_gaussian_weights=False)

        prob = np.ones((512, 512), dtype=np.float32)

        meta = PatchMeta(
            x=0, y=0, col=0, row=0, patch=np.zeros((512, 512, 3), dtype=np.uint8)
        )

        stitcher.add_patch(meta, prob)

        mask = stitcher.get_mask(threshold=0.5)

        assert mask[0, 0] == 255

    def test_zero_prob_gives_background(self):

        from writer.stitcher import MaskStitcher

        from reader.tiler import PatchMeta

        tiler = self._make_mock_tiler()

        stitcher = MaskStitcher(
            tiler, downsample_factor=1, use_gaussian_weights=False)

        prob = np.zeros((512, 512), dtype=np.float32)

        meta = PatchMeta(
            x=0, y=0, col=0, row=0, patch=np.zeros((512, 512, 3), dtype=np.uint8)
        )

        stitcher.add_patch(meta, prob)

        mask = stitcher.get_mask(threshold=0.5)

        assert mask[0, 0] == 0


class TestSegmentationModel:

    def test_load_nonexistent_model_raises(self, tmp_path):

        from inference.model import SegmentationModel

        with pytest.raises(FileNotFoundError):

            SegmentationModel(tmp_path / "nonexistent.pt")

    def test_predict_returns_correct_shape(self, tmp_path):
        """Test model wrapper with a fake TorchScript model."""

        import torch

        from inference.model import SegmentationModel

        class FakeModel(torch.nn.Module):

            def forward(self, x: torch.Tensor) -> torch.Tensor:

                return torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3])

        model_path = tmp_path / "fake.pt"

        scripted = torch.jit.script(FakeModel())

        scripted.save(str(model_path))

        seg_model = SegmentationModel(model_path, device="cpu", threshold=0.5)

        patches = [np.zeros((512, 512, 3), dtype=np.uint8) for _ in range(3)]

        probs = seg_model.predict_batch(patches)

        assert len(probs) == 3

        assert probs[0].shape == (512, 512)
