"""
Patch tiler: generates patch coordinates across a WSI without loading the full image.

Key features:
- Generator-based: only one batch of patches lives in memory at a time
- Tissue detection: skips blank/background patches using Otsu thresholding on thumbnail
- Configurable overlap to reduce boundary seam artifacts
"""
from dataclasses import dataclass
from typing import Generator, List, Optional

import numpy as np

from layers.logger.logger import get_logger
from reader.reader import WSIReader

logger = get_logger(__name__)


@dataclass
class PatchMeta:
    x: int
    y: int
    col: int
    row: int
    patch: np.ndarray


class TissueMask:
    """
    Lightweight tissue detector operating on a WSI thumbnail.
    Uses Otsu thresholding on the saturation channel to separate
    tissue (stained pink/purple) from slide background (white/grey).
    """

    def __init__(self, thumbnail: np.ndarray, thumbnail_downsample: float) -> None:
        self._mask = self._compute_mask(thumbnail)
        self._ds = thumbnail_downsample
        self._thumb_h, self._thumb_w = self._mask.shape

    @staticmethod
    def _compute_mask(rgb: np.ndarray) -> np.ndarray:
        import cv2
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        _, binary = cv2.threshold(
            sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return binary > 0

    def tissue_ratio(self, x0: int, y0: int, w: int, h: int) -> float:
        tx0 = int(x0 / self._ds)
        ty0 = int(y0 / self._ds)
        tx1 = min(int((x0 + w) / self._ds) + 1, self._thumb_w)
        ty1 = min(int((y0 + h) / self._ds) + 1, self._thumb_h)
        if tx1 <= tx0 or ty1 <= ty0:
            return 0.0
        return float(self._mask[ty0:ty1, tx0:tx1].mean())


class PatchTiler:
    """
    Iterates over a WSI in a grid of overlapping patches.
    Generator-based: only batch_size patches in memory at a time.
    """

    def __init__(
        self,
        reader: WSIReader,
        patch_size: int,
        overlap: int,
        target_mpp: float,
        tissue_threshold: float = 0.05,
    ) -> None:
        self.reader = reader
        self.patch_size = patch_size
        self.overlap = overlap
        self.target_mpp = target_mpp
        self.tissue_threshold = tissue_threshold

        info = reader.info
        self.level, self.extra_ds = reader.get_best_level_for_mpp(target_mpp)
        self.slide_w, self.slide_h = info.width, info.height

        level_ds = info.level_downsamples[self.level]
        self.step_l0 = int((patch_size - overlap) * level_ds * self.extra_ds)
        self.patch_size_l0 = int(patch_size * level_ds * self.extra_ds)
        self.n_cols = max(1, int(np.ceil(self.slide_w / self.step_l0)))
        self.n_rows = max(1, int(np.ceil(self.slide_h / self.step_l0)))

        logger.info(
            f"Tiler: {self.n_cols}×{self.n_rows} grid "
            f"({self.n_cols * self.n_rows} total patches), "
            f"step={self.step_l0}px (level-0), level={self.level}"
        )

    def build_tissue_mask(self, max_thumb_size: int = 2048) -> TissueMask:
        thumb = self.reader.read_thumbnail(max_thumb_size)
        thumb_w = thumb.shape[1]
        thumb_ds = self.slide_w / thumb_w
        logger.debug(
            f"Thumbnail: {thumb.shape[1]}×{thumb.shape[0]}, downsample={thumb_ds:.1f}x")
        return TissueMask(thumb, thumb_ds)

    def iter_patches(self, tissue_mask: Optional[TissueMask] = None) -> Generator[PatchMeta, None, None]:
        skipped = 0
        total = self.n_cols * self.n_rows
        for row in range(self.n_rows):
            for col in range(self.n_cols):
                x0 = col * self.step_l0
                y0 = row * self.step_l0
                x0 = min(x0, max(0, self.slide_w - self.patch_size_l0))
                y0 = min(y0, max(0, self.slide_h - self.patch_size_l0))
                if tissue_mask is not None:
                    ratio = tissue_mask.tissue_ratio(
                        x0, y0, self.patch_size_l0, self.patch_size_l0)
                    if ratio < self.tissue_threshold:
                        skipped += 1
                        continue
                patch = self.reader.read_patch(
                    x=x0, y=y0, patch_size=self.patch_size,
                    level=self.level, extra_downsample=self.extra_ds,
                )
                yield PatchMeta(x=x0, y=y0, col=col, row=row, patch=patch)
        logger.info(
            f"Tiling complete: {total - skipped}/{total} patches extracted "
            f"({skipped} skipped as background)"
        )

    def iter_batches(self, batch_size: int, tissue_mask: Optional[TissueMask] = None) -> Generator[List[PatchMeta], None, None]:
        batch: List[PatchMeta] = []
        for patch_meta in self.iter_patches(tissue_mask):
            batch.append(patch_meta)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
