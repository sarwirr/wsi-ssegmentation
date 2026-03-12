"""
Model wrapper for TorchScript segmentation models.

Handles:
- Loading jit-scripted .pt files
- Batched inference with automatic device management
- Automatic output shape detection on first forward pass
- Sigmoid (binary) or Softmax (multi-class) output handling
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from layers.logger.logger import get_logger

logger = get_logger(__name__)


class SegmentationModel:
    """
    Wraps a TorchScript binary segmentation model.

    On the first inference call, the model output shape is inspected
    to determine the correct post-processing strategy:
      - 1 channel  → sigmoid on logits
      - N channels → softmax, take channel 1 as foreground probability
    """

    def __init__(
        self,
        model_path: "str | Path",
        device: str = "cpu",
        threshold: float = 0.5,
    ) -> None:
        self.device = torch.device(device)
        self.threshold = threshold
        self._model = self._load(Path(model_path))
        self._n_channels: Optional[int] = None  # Detected on first call

    def _load(self, path: Path) -> torch.jit.ScriptModule:
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        logger.info(f"Loading TorchScript model from {path} on {self.device}")
        try:
            model = torch.jit.load(str(path), map_location=self.device)
            model.eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load TorchScript model: {e}") from e

        logger.info("Model loaded successfully.")
        return model

    def _postprocess(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Convert raw model output to a (B, H, W) probability map in [0, 1].

        Detects output format on first call and logs it once.
        """
        n_channels = logits.shape[1]

        if self._n_channels is None:
            self._n_channels = n_channels
            if n_channels == 1:
                logger.info(
                    "Model output: 1 channel — interpreting as binary logits (sigmoid)."
                )
            else:
                logger.info(
                    f"Model output: {n_channels} channels — interpreting as "
                    f"multi-class logits (softmax, channel 1 = foreground)."
                )

        if n_channels == 1:
            return torch.sigmoid(logits).squeeze(1)  # (B, H, W)
        else:
            # Softmax across channel dim, take foreground class (index 1)
            return torch.softmax(logits, dim=1)[:, 1, :, :]  # (B, H, W)

    @torch.no_grad()
    def predict_batch(self, patches: List[np.ndarray]) -> List[np.ndarray]:
        """
        Run inference on a batch of RGB uint8 patches.

        Args:
            patches: List of (H, W, 3) uint8 numpy arrays.

        Returns:
            List of (H, W) float32 probability maps in [0, 1].
        """
        batch = np.stack(patches, axis=0).astype(np.float32) / 255.0
        batch = batch.transpose(0, 3, 1, 2)  # BHWC → BCHW
        tensor = torch.from_numpy(batch).to(self.device)

        logits = self._model(tensor)
        probs = self._postprocess(logits)

        return [p.cpu().numpy() for p in probs]

    def predict_batch_binary(self, patches: List[np.ndarray]) -> List[np.ndarray]:
        """Run inference and threshold to binary uint8 masks (0 or 255)."""
        probs = self.predict_batch(patches)
        return [(p >= self.threshold).astype(np.uint8) * 255 for p in probs]
