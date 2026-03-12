"""
WSI reader abstraction layer.
Wraps OpenSlide to provide MPP-aware level selection and
memory-efficient patch extraction without loading the full image.
"""
import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import openslide

from layers.logger.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_FORMATS = {".svs", ".tiff", ".tif",
                     ".ndpi", ".scn", ".mrxs", ".vms", ".vmu", ".bif"}


@dataclass(frozen=True)
class WSIInfo:
    path: Path
    level_count: int
    level_dimensions: tuple
    level_downsamples: tuple
    mpp_x: Optional[float]
    mpp_y: Optional[float]
    width: int
    height: int


@dataclass(frozen=True)
class PatchCoord:
    x: int
    y: int
    w: int
    h: int
    level: int


class WSIReader:
    """
    Context-manager wrapper around OpenSlide.
    Opens the slide once and provides:
      - MPP-based level selection
      - Lazy patch extraction (no full-image loads)
      - Metadata inspection
    """

    def __init__(self, path) -> None:
        self.path = Path(path)
        self._slide: Optional[openslide.OpenSlide] = None
        if self.path.suffix.lower() not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {self.path.suffix}. "
                f"Supported: {SUPPORTED_FORMATS}"
            )

    def __enter__(self) -> "WSIReader":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def open(self) -> None:
        if self._slide is not None:
            return
        logger.debug(f"Opening WSI: {self.path}")
        try:
            self._slide = openslide.open_slide(str(self.path))
        except openslide.OpenSlideError as e:
            raise IOError(f"Failed to open slide {self.path}: {e}") from e

    def close(self) -> None:
        if self._slide is not None:
            self._slide.close()
            self._slide = None
            logger.debug(f"Closed WSI: {self.path}")

    @property
    def slide(self) -> openslide.OpenSlide:
        if self._slide is None:
            raise RuntimeError(
                "WSIReader is not open. Use as context manager.")
        return self._slide

    @property
    def info(self) -> WSIInfo:
        s = self.slide
        mpp_x = mpp_y = None
        with contextlib.suppress(Exception):
            mpp_x = float(s.properties.get(
                openslide.PROPERTY_NAME_MPP_X, 0)) or None
            mpp_y = float(s.properties.get(
                openslide.PROPERTY_NAME_MPP_Y, 0)) or None
        w0, h0 = s.level_dimensions[0]
        return WSIInfo(
            path=self.path,
            level_count=s.level_count,
            level_dimensions=tuple(s.level_dimensions),
            level_downsamples=tuple(s.level_downsamples),
            mpp_x=mpp_x,
            mpp_y=mpp_y,
            width=w0,
            height=h0,
        )

    def get_best_level_for_mpp(self, target_mpp: float) -> Tuple[int, float]:
        info = self.info
        if info.mpp_x is None:
            logger.warning(
                "MPP metadata not found in WSI. Assuming level 0 is at target MPP.")
            return 0, 1.0
        effective_mpps = [info.mpp_x * ds for ds in info.level_downsamples]
        logger.debug(
            f"Slide MPP: {info.mpp_x:.4f}, effective MPPs: {[f'{m:.3f}' for m in effective_mpps]}")
        best_level = 0
        for lvl, mpp in enumerate(effective_mpps):
            if mpp <= target_mpp:
                best_level = lvl
            else:
                break
        extra_downsample = target_mpp / effective_mpps[best_level]
        logger.debug(
            f"Selected level {best_level} (MPP={effective_mpps[best_level]:.4f}), extra_ds={extra_downsample:.3f}")
        return best_level, extra_downsample

    def read_patch(self, x: int, y: int, patch_size: int, level: int, extra_downsample: float = 1.0) -> np.ndarray:
        read_size = int(round(patch_size * extra_downsample))
        img = self.slide.read_region(
            location=(x, y), level=level, size=(read_size, read_size))
        img = img.convert("RGB")
        patch = np.array(img, dtype=np.uint8)
        if extra_downsample != 1.0 or patch.shape[:2] != (patch_size, patch_size):
            import cv2
            patch = cv2.resize(patch, (patch_size, patch_size),
                               interpolation=cv2.INTER_LINEAR)
        return patch

    def read_thumbnail(self, max_size: int = 1024) -> np.ndarray:
        thumb = self.slide.get_thumbnail((max_size, max_size))
        return np.array(thumb.convert("RGB"), dtype=np.uint8)
