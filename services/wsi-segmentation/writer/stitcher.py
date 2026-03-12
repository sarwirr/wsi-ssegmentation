"""
Mask stitcher: reassembles patch predictions into a full-slide mask.

Memory strategy (3 layers):
1. Auto downsample — canvas size is computed to fit within a RAM budget.
   If the canvas at the requested downsample_factor would exceed the budget,
   the factor is increased automatically until it fits.
2. np.memmap       — canvas lives on disk, not in heap RAM.
3. madvise()       — after writing rows, MADV_DONTNEED evicts pages from the
                     OS page cache so Linux doesn't cache them back into RAM.
4. Chunked read    — finalisation reads one strip at a time.

Result: peak RAM for the canvas is bounded by RAM_BUDGET_MB regardless of
slide size.
"""
from __future__ import annotations

import atexit
import ctypes
import mmap
import platform
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import psutil

from layers.logger.logger import get_logger
from reader.tiler import PatchMeta, PatchTiler

logger = get_logger(__name__)

# ── madvise setup ─────────────────────────────────────────────────────────────

MADV_DONTNEED = 4
MADV_SEQUENTIAL = 2

_madvise_fn = None


def _get_madvise():
    global _madvise_fn
    if _madvise_fn is not None:
        return _madvise_fn
    if platform.system() != "Linux":
        return None
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        fn = libc.madvise
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _madvise_fn = fn
        return fn
    except Exception as e:
        logger.warning(f"madvise unavailable: {e} — page eviction disabled.")
        return None


def _madvise(arr: np.memmap, row_start: int, row_end: int, advice: int) -> None:
    fn = _get_madvise()
    if fn is None:
        return
    PAGE_SIZE = mmap.PAGESIZE
    itemsize = arr.dtype.itemsize
    width = arr.shape[1]
    byte_off = row_start * width * itemsize
    byte_len = (row_end - row_start) * width * itemsize
    al_off = (byte_off // PAGE_SIZE) * PAGE_SIZE
    al_len = ((byte_len + (byte_off - al_off) +
              PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    fn(arr.ctypes.data + al_off, al_len, advice)

# ── helpers ───────────────────────────────────────────────────────────────────


def _gaussian_weight_map(size: int, sigma_ratio: float = 0.35) -> np.ndarray:
    ax = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(ax, ax)
    return np.exp(-(xx**2 + yy**2) / (2 * sigma_ratio**2)).astype(np.float32)


def _choose_downsample(
    slide_w: int,
    slide_h: int,
    scale_per_ds1: float,
    requested_ds: int,
    ram_budget_mb: float,
) -> int:
    """
    Return the smallest downsample_factor >= requested_ds such that
    both float32 canvas buffers (accum + weights) fit within ram_budget_mb.
    """
    ds = requested_ds
    while True:
        scale = scale_per_ds1 / ds
        w = int(np.ceil(slide_w * scale))
        h = int(np.ceil(slide_h * scale))
        canvas_mb = w * h * 4 * 2 / 1e6   # 2 × float32
        if canvas_mb <= ram_budget_mb:
            return ds
        ds *= 2
        if ds > 512:   # hard cap — something is very wrong
            logger.warning(
                "Could not fit canvas in RAM budget even at ds=512; using 512.")
            return 512


# ── MaskStitcher ──────────────────────────────────────────────────────────────

class MaskStitcher:
    """
    Accumulates patch-level predictions into a single canvas.

    The canvas size is chosen automatically to stay within RAM_BUDGET_MB
    (default: 25% of available system RAM).  madvise(DONTNEED) is issued
    after each batch of rows to prevent Linux from caching pages.
    """

    EVICT_INTERVAL_ROWS = 512
    RAM_BUDGET_FRACTION = 0.25   # Use at most 25% of available RAM for canvas

    def __init__(
        self,
        tiler: PatchTiler,
        downsample_factor: int = 1,
        use_gaussian_weights: bool = True,
        tmp_dir: Optional[Path] = None,
        ram_budget_mb: Optional[float] = None,
    ) -> None:
        self.tiler = tiler

        # ── Determine RAM budget ──────────────────────────────────────────
        if ram_budget_mb is None:
            available_mb = psutil.virtual_memory().available / 1e6
            ram_budget_mb = available_mb * self.RAM_BUDGET_FRACTION
            logger.info(
                f"Available RAM: {available_mb:.0f} MB — "
                f"canvas budget: {ram_budget_mb:.0f} MB ({self.RAM_BUDGET_FRACTION:.0%})"
            )

        # ── Choose downsample factor to fit budget ────────────────────────
        level_ds = tiler.reader.info.level_downsamples[tiler.level]
        scale_per_ds1 = 1.0 / (level_ds * tiler.extra_ds)

        actual_ds = _choose_downsample(
            tiler.slide_w, tiler.slide_h,
            scale_per_ds1, downsample_factor, ram_budget_mb,
        )
        if actual_ds != downsample_factor:
            logger.warning(
                f"Requested downsample_factor={downsample_factor} would exceed "
                f"RAM budget ({ram_budget_mb:.0f} MB). "
                f"Automatically increased to {actual_ds}."
            )

        self.ds = actual_ds
        self._scale = scale_per_ds1 / actual_ds

        mask_w = int(np.ceil(tiler.slide_w * self._scale))
        mask_h = int(np.ceil(tiler.slide_h * self._scale))
        canvas_mb = mask_w * mask_h * 4 * 2 / 1e6

        logger.info(
            f"Mask canvas: {mask_w}x{mask_h} px | "
            f"downsample_factor={actual_ds} | "
            f"on-disk buffers: {canvas_mb:.0f} MB | "
            f"page eviction: {'enabled' if _get_madvise() is not None else 'disabled'}"
        )

        self._mask_w = mask_w
        self._mask_h = mask_h
        self._last_evict_row = 0

        # ── Memmap backing files ──────────────────────────────────────────
        self._tmpdir = tempfile.mkdtemp(prefix="wsi_stitch_", dir=tmp_dir)
        accum_path = Path(self._tmpdir) / "accum.dat"
        weights_path = Path(self._tmpdir) / "weights.dat"

        self._accum = np.memmap(
            accum_path,   dtype="float32", mode="w+", shape=(mask_h, mask_w))
        self._weights = np.memmap(
            weights_path, dtype="float32", mode="w+", shape=(mask_h, mask_w))

        atexit.register(self._cleanup)

        patch_size_out = max(1, tiler.patch_size // actual_ds)
        self._patch_out = patch_size_out
        self._weight_map = (
            _gaussian_weight_map(patch_size_out)
            if use_gaussian_weights
            else np.ones((patch_size_out, patch_size_out), dtype=np.float32)
        )

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def _cleanup(self) -> None:
        import shutil
        try:
            del self._accum
            del self._weights
            shutil.rmtree(self._tmpdir, ignore_errors=True)
        except Exception:
            pass

    # ── Accumulation ──────────────────────────────────────────────────────────

    def add_patch(self, meta: PatchMeta, prob_map: np.ndarray) -> None:
        import cv2
        if prob_map.shape[0] != self._patch_out:
            prob_map = cv2.resize(
                prob_map, (self._patch_out, self._patch_out),
                interpolation=cv2.INTER_LINEAR,
            )
        mx = int(round(meta.x * self._scale))
        my = int(round(meta.y * self._scale))
        x_end = min(mx + self._patch_out, self._mask_w)
        y_end = min(my + self._patch_out, self._mask_h)
        pw, ph = x_end - mx, y_end - my
        if pw <= 0 or ph <= 0:
            return

        self._accum[my:y_end, mx:x_end] += prob_map[:ph, :pw] * \
            self._weight_map[:ph, :pw]
        self._weights[my:y_end, mx:x_end] += self._weight_map[:ph, :pw]

        # Evict rows safely behind the write head
        evict_up_to = max(0, my - self.EVICT_INTERVAL_ROWS)
        if evict_up_to > self._last_evict_row:
            self._accum.flush()
            self._weights.flush()
            _madvise(self._accum,   self._last_evict_row,
                     evict_up_to, MADV_DONTNEED)
            _madvise(self._weights, self._last_evict_row,
                     evict_up_to, MADV_DONTNEED)
            self._last_evict_row = evict_up_to

    def add_batch(self, metas: List[PatchMeta], prob_maps: List[np.ndarray]) -> None:
        for meta, prob in zip(metas, prob_maps):
            self.add_patch(meta, prob)

    # ── Finalisation ──────────────────────────────────────────────────────────

    def get_mask(self, threshold: float = 0.5, chunk_rows: int = 512) -> np.ndarray:
        """
        Finalise: flush, evict remaining write-cached pages, then read back
        sequentially in strips of chunk_rows to keep RAM bounded.
        """
        self._accum.flush()
        self._weights.flush()
        _madvise(self._accum,   self._last_evict_row,
                 self._mask_h, MADV_DONTNEED)
        _madvise(self._weights, self._last_evict_row,
                 self._mask_h, MADV_DONTNEED)
        _madvise(self._accum,   0, self._mask_h, MADV_SEQUENTIAL)
        _madvise(self._weights, 0, self._mask_h, MADV_SEQUENTIAL)

        binary = np.zeros((self._mask_h, self._mask_w), dtype=np.uint8)
        for y0 in range(0, self._mask_h, chunk_rows):
            y1 = min(y0 + chunk_rows, self._mask_h)
            a = np.array(self._accum[y0:y1])
            w = np.array(self._weights[y0:y1])
            with np.errstate(invalid="ignore", divide="ignore"):
                avg = np.where(w > 0, a / w, 0.0)
            binary[y0:y1] = (avg >= threshold).astype(np.uint8) * 255

        tissue_pct = 100 * binary.mean() / 255
        logger.info(
            f"Mask finalised: {binary.shape}, tissue coverage={tissue_pct:.1f}%")
        return binary

    def get_probability_map(self, chunk_rows: int = 512) -> np.ndarray:
        self._accum.flush()
        self._weights.flush()
        _madvise(self._accum,   0, self._mask_h, MADV_SEQUENTIAL)
        _madvise(self._weights, 0, self._mask_h, MADV_SEQUENTIAL)
        result = np.zeros((self._mask_h, self._mask_w), dtype=np.float32)
        for y0 in range(0, self._mask_h, chunk_rows):
            y1 = min(y0 + chunk_rows, self._mask_h)
            a = np.array(self._accum[y0:y1])
            w = np.array(self._weights[y0:y1])
            with np.errstate(invalid="ignore", divide="ignore"):
                result[y0:y1] = np.where(w > 0, a / w, 0.0)
        return result
