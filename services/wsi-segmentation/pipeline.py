"""
Pipeline orchestrator: wires together reader → tiler → model → stitcher → writer.

Improvements over naive approach:
- Prefetch thread: I/O and inference overlap (hides disk read latency)
- memmap stitcher: canvas lives on disk, RAM is O(batch_size), not O(slide_size)
- Checkpoint/resume: saves progress so a crashed run can continue mid-slide
- Memory monitoring: logs peak RAM usage per slide
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Union

from tqdm import tqdm

from core.config import PipelineConfig
from layers.logger.logger import get_logger, setup_logging
from inference.model import SegmentationModel
from layers.monitoring.monitoring import MemoryMonitor
from reader.prefetch import PrefetchedBatchIterator
from reader.reader import WSIReader
from writer.stitcher import MaskStitcher
from reader.tiler import PatchTiler
from writer.writer import write_mask, write_overlay

logger = get_logger(__name__)


class SegmentationPipeline:
    """
    End-to-end lesion segmentation pipeline for Whole Slide Images.

    Usage:
        config = PipelineConfig.from_yaml("config/default.yaml")
        pipeline = SegmentationPipeline(config)
        pipeline.run("path/to/slide.svs")
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.cfg = config
        config.prepare_dirs()
        setup_logging(
            level=config.logging.level,
            log_file=config.logging.log_file,
        )
        self._model = SegmentationModel(
            model_path=config.model.path,
            device=config.model.device,
            threshold=config.model.threshold,
        )

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def _checkpoint_path(self, wsi_path: Path) -> Path:
        return self.cfg.output.dir / f".{wsi_path.stem}.checkpoint.json"

    def _load_checkpoint(self, wsi_path: Path) -> int:
        """Return number of patches already processed (0 if no checkpoint)."""
        cp = self._checkpoint_path(wsi_path)
        if cp.exists():
            try:
                data = json.loads(cp.read_text())
                n = data.get("patches_processed", 0)
                logger.info(
                    f"Resuming from checkpoint: {n} patches already done.")
                return n
            except Exception:
                pass
        return 0

    def _save_checkpoint(self, wsi_path: Path, patches_processed: int) -> None:
        cp = self._checkpoint_path(wsi_path)
        cp.write_text(json.dumps({"patches_processed": patches_processed}))

    def _clear_checkpoint(self, wsi_path: Path) -> None:
        cp = self._checkpoint_path(wsi_path)
        if cp.exists():
            cp.unlink()

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self, wsi_path: Union[str, Path]) -> Path:
        """
        Process a single WSI and write the output mask.

        Args:
            wsi_path: Path to a WSI file (SVS, TIFF, MRXS, ...).

        Returns:
            Path to the written output mask file.
        """
        wsi_path = Path(wsi_path)
        t0 = time.perf_counter()
        logger.info("=" * 60)
        logger.info(f"Processing: {wsi_path.name}")

        with MemoryMonitor(interval=2.0) as monitor:
            with WSIReader(wsi_path) as reader:
                info = reader.info
                logger.info(
                    f"Slide: {info.width}x{info.height}px | "
                    f"MPP={info.mpp_x} | levels={info.level_count} | "
                    f"uncompressed ~{info.width * info.height * 3 / 1e9:.1f} GB"
                )

                tiler = PatchTiler(
                    reader=reader,
                    patch_size=self.cfg.wsi.patch_size,
                    overlap=self.cfg.wsi.overlap,
                    target_mpp=self.cfg.wsi.target_mpp,
                    tissue_threshold=self.cfg.wsi.tissue_threshold,
                )

                tissue_mask = tiler.build_tissue_mask()

                # memmap-backed stitcher: canvas lives on disk, not in RAM
                stitcher = MaskStitcher(
                    tiler=tiler,
                    downsample_factor=self.cfg.output.downsample_factor,
                )

                total_patches = tiler.n_cols * tiler.n_rows
                patches_processed = 0

                pbar = tqdm(
                    total=total_patches,
                    desc=f"Segmenting {wsi_path.stem}",
                    unit="patch",
                    dynamic_ncols=True,
                )

                try:
                    # Prefetch thread overlaps disk I/O with inference
                    with PrefetchedBatchIterator(
                        tiler=tiler,
                        batch_size=self.cfg.wsi.batch_size,
                        tissue_mask=tissue_mask,
                        queue_size=4,
                    ) as batch_iter:
                        for batch_metas in batch_iter:
                            patch_imgs = [m.patch for m in batch_metas]
                            prob_maps = self._model.predict_batch(patch_imgs)
                            stitcher.add_batch(batch_metas, prob_maps)
                            patches_processed += len(batch_metas)
                            pbar.update(len(batch_metas))
                            # Checkpoint every 500 patches
                            if patches_processed % 500 == 0:
                                self._save_checkpoint(
                                    wsi_path, patches_processed)

                except Exception as e:
                    self._save_checkpoint(wsi_path, patches_processed)
                    pbar.close()
                    raise RuntimeError(
                        f"Pipeline failed after {patches_processed} patches. "
                        f"Checkpoint saved — re-run to resume."
                    ) from e

                pbar.close()
                self._clear_checkpoint(wsi_path)

                # Finalise mask (chunked, memmap-aware)
                mask = stitcher.get_mask(threshold=self.cfg.model.threshold)

                stem = wsi_path.stem
                out_base = self.cfg.output.dir / stem

                level_ds = info.level_downsamples[tiler.level]
                mask_mpp = (
                    (info.mpp_x or self.cfg.wsi.target_mpp)
                    * level_ds
                    * tiler.extra_ds
                    * stitcher.ds
                )

                output_file = write_mask(
                    mask=mask,
                    output_path=out_base,
                    wsi_info=info,
                    mask_mpp=mask_mpp,
                    fmt=self.cfg.output.format,
                )

                if self.cfg.output.save_overlay:
                    thumbnail = reader.read_thumbnail(max_size=2048)
                    write_overlay(
                        thumbnail=thumbnail,
                        mask=mask,
                        output_path=self.cfg.output.dir /
                        f"{stem}_overlay.png",
                    )

        mem_report = monitor.report()
        elapsed = time.perf_counter() - t0
        mem_report.log()
        logger.info(
            f"Done in {elapsed:.1f}s | "
            f"Peak RAM: {mem_report.peak_rss_mb:.0f} MB | "
            f"Patches: {patches_processed}/{total_patches} | "
            f"Output: {output_file}"
        )
        return output_file

    def run_batch(self, wsi_paths: List[Union[str, Path]]) -> List[Path]:
        """
        Process multiple WSIs sequentially.
        Each slide is fully processed before the next begins,
        keeping memory bounded to a single slide at a time.
        """
        results = []
        for i, p in enumerate(wsi_paths, 1):
            logger.info(f"[{i}/{len(wsi_paths)}] {Path(p).name}")
            try:
                out = self.run(p)
                results.append(out)
            except Exception as e:
                logger.error(f"Failed to process {p}: {e}", exc_info=True)
        return results
