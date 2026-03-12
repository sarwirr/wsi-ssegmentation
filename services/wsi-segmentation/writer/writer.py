"""
Mask writer: saves the output binary mask to disk.
Supports GeoTIFF with spatial metadata and PNG fallback.
"""
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from layers.logger.logger import get_logger
from reader.reader import WSIInfo

logger = get_logger(__name__)


def write_mask(
    mask: np.ndarray,
    output_path: Path,
    wsi_info: WSIInfo,
    mask_mpp: Optional[float],
    fmt: str = "tiff",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "tiff":
        return _write_tiff(mask, output_path.with_suffix(".tiff"), wsi_info, mask_mpp)
    elif fmt == "png":
        return _write_png(mask, output_path.with_suffix(".png"))
    else:
        raise ValueError(
            f"Unsupported output format: {fmt!r}. Use 'tiff' or 'png'.")


def _write_tiff(mask: np.ndarray, path: Path, wsi_info: WSIInfo, mask_mpp: Optional[float]) -> Path:
    try:
        import tifffile
    except ImportError as e:
        raise ImportError(
            "tifffile is required for TIFF output: pip install tifffile") from e

    metadata = {}
    resolution = None
    resolution_unit = None

    if mask_mpp is not None:
        px_per_cm = 1e4 / mask_mpp
        resolution = (px_per_cm, px_per_cm)
        resolution_unit = 3
        metadata["PhysicalSizeX"] = mask_mpp
        metadata["PhysicalSizeY"] = mask_mpp
        metadata["PhysicalSizeXUnit"] = "µm"
        metadata["PhysicalSizeYUnit"] = "µm"

    logger.info(
        f"Writing TIFF mask to {path} (shape={mask.shape}, mpp={mask_mpp})")
    tifffile.imwrite(
        str(path),
        mask,
        photometric="minisblack",
        compression="lzw",
        tile=(256, 256),
        resolution=resolution,
        resolutionunit=resolution_unit,
        metadata=metadata or None,
    )
    logger.info(f"Mask saved: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def _write_png(mask: np.ndarray, path: Path) -> Path:
    import cv2
    logger.info(f"Writing PNG mask to {path}")
    cv2.imwrite(str(path), mask)
    logger.info(f"Mask saved: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def write_overlay(
    thumbnail: np.ndarray,
    mask: np.ndarray,
    output_path: Path,
    alpha: float = 0.45,
    color: Tuple[int, int, int] = (255, 80, 80),
) -> Path:
    import cv2
    h, w = thumbnail.shape[:2]
    mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    overlay = thumbnail.copy()
    tissue_px = mask_resized > 0
    for c, val in enumerate(color):
        channel = overlay[:, :, c].astype(np.float32)
        channel[tissue_px] = channel[tissue_px] * (1 - alpha) + val * alpha
        overlay[:, :, c] = channel.clip(0, 255).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    logger.info(f"Overlay saved: {output_path}")
    return output_path
