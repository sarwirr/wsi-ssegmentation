"""
CLI entrypoint for the WSI segmentation pipeline.

Usage examples:
    python run.py slide.svs
    python run.py slide.svs --config config/default.yaml
    python run.py slides/ --config config/default.yaml
    python run.py slide.svs --device cuda --batch-size 16
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from core.config import PipelineConfig
from pipeline import SegmentationPipeline

app = typer.Typer(
    name="wsi-seg",
    help="Memory-efficient lesion segmentation pipeline for Whole Slide Images.",
    add_completion=False,
)

SUPPORTED_SUFFIXES = {".svs", ".tiff", ".tif",
                      ".ndpi", ".scn", ".mrxs", ".vms", ".vmu", ".bif"}


@app.command()
def main(
    input_path: Path = typer.Argument(
        ...,
        help="Path to a WSI file or a directory containing WSI files.",
        exists=True,
    ),
    config: Path = typer.Option(
        "core/default.yaml",
        "--config", "-c",
        help="Path to the YAML configuration file.",
    ),
    model_path: Optional[Path] = typer.Option(
        None,
        "--model", "-m",
        help="Override model path from config.",
    ),
    device: Optional[str] = typer.Option(
        None,
        "--device",
        help="Override compute device: 'cpu' or 'cuda'.",
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size", "-b",
        help="Override inference batch size.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Override output directory.",
    ),
    overlay: bool = typer.Option(
        False,
        "--overlay",
        help="Save a QC overlay image alongside the mask.",
    ),
) -> None:
    cfg = PipelineConfig.from_yaml(config)

    if model_path is not None:
        cfg.model.path = model_path
    if device is not None:
        cfg.model.device = device  # type: ignore[assignment]
    if batch_size is not None:
        cfg.wsi.batch_size = batch_size
    if output_dir is not None:
        cfg.output.dir = output_dir
    if overlay:
        cfg.output.save_overlay = True

    if input_path.is_dir():
        wsi_files = [
            p for p in sorted(input_path.rglob("*"))
            if p.suffix.lower() in SUPPORTED_SUFFIXES
        ]
        if not wsi_files:
            typer.echo(
                f"No supported WSI files found in {input_path}", err=True)
            raise typer.Exit(1)
        typer.echo(f"Found {len(wsi_files)} WSI file(s) to process.")
    else:
        wsi_files = [input_path]

    pipeline = SegmentationPipeline(cfg)
    pipeline.run_batch(wsi_files)


if __name__ == "__main__":
    app()
