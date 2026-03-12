# Primaa WSI Lesion Segmentation Platform

A production-ready, highly modular platform for performing automatic lesion segmentation on Whole Slide Images (WSIs). Designed specifically to meet the engineering requirements of the Primaa Technical Test for the ML Platform Engineer role.

WSIs are massive, gigapixel images stored in pyramidal formats.This platform processes them safely and efficiently by utilizing a decoupled, event-driven architecture that bounds memory usage and maximizes hardware utilization, ensuring scalability and modularity.



## Table of Contents

- [Platform Architecture](#platform-architecture)
- [Core Features & Technical Decisions](#core-features--technical-decisions)
- [Project Structure](#project-structure)
- [Setup & Deployment](#setup--deployment)
- [Configuration](#configuration)
- [Extensibility & Service Integration](#extensibility--service-integration)
- [Future Roadmap (Platform Scaling)](#future-roadmap-platform-scaling)



## Platform Architecture

Rather than a monolithic script, this project is designed as a **Platform-as-a-Service (PaaS) Proof of Concept**. It separates global platform concerns from the specific domain logic of WSI segmentation, satisfying the need for extreme modularity and future integration.

The processing pipeline is broken into three distinct, decoupled domains:
1. **Reader (Ingestion):** Streams WSI metadata without loading the gigapixel image into RAM. It identifies tissue (ignoring blank glass) and emits tile coordinates.
2. **Inference (Processing):** A resident worker that holds the pre-trained binary semantic segmentation model (U-Net based, 512x512 patches at 0.88 mpp equivalent to 10x magnification) in memory. It processes incoming tile coordinates normalized between 0 and 1, and emits a pixel-wise logits map.
3. **Writer (Aggregation):** Listens for processed logits and reassembles them onto an on-disk canvas, ultimately generating a binary mask that maintains strict spatial consistency with the original WSI.



## Core Features & Technical Decisions

* **Memory-Safe Stitching (`np.memmap`):** To handle images that exceed available system memory, the Writer domain uses an on-disk canvas. RAM usage is strictly bounded regardless of the WSI size.
* **Shared Platform Layers:** Logging and monitoring are extracted into a shared architecture. If Primaa adds a new service tomorrow, it instantly inherits the exact same professional telemetry and error handling.
* **Persistent Model Hosting:** The provided JIT script model is loaded exactly once by the Inference module. This avoids the severe performance penalty of re-loading the model for every slide or batch.
* **I/O Prefetching:** A background thread pre-fetches the next batch of WSI data while the GPU/CPU is processing the current batch, effectively hiding disk latency.
* **Smart Tissue Detection:** Uses Otsu thresholding on the WSI thumbnail to skip empty background patches, drastically reducing compute time.



## Project Structure

```text
.
├── shared/                     # GLOBAL PLATFORM LAYERS (Reusable)
│   ├── logger/                 # Unified logging strategy
│   └── monitoring/             # Telemetry & resource tracking
├── services/
│   └── wsi-segmentation/       # DOMAIN SERVICE: Lesion Segmentation
│       ├── core/               # Validation, config, and local model storage
│       ├── reader/             # Data ingestion: OpenSlide WSI reader & patch tiler
│       ├── inference/          # ML Engine: TorchScript JIT wrapper
│       ├── writer/             # Output generation: Memmap stitcher & GeoTIFF writer
│       ├── layers/             # Local symlink/copy of shared layers (for dev)
│       ├── app.py              # Service Entrypoint
│       └── pipeline.py         # Internal module orchestrator
└── README.md

```



## Setup & Deployment

The platform is designed to handle standard digital pathology formats (SVS/TIFF).

### Docker 

The service is fully containerized, providing a clear method to reproduce the execution environment.

```bash
# Build the segmentation service
docker build -t primaa/wsi-seg -f services/wsi-segmentation/Dockerfile .

# Run a segmentation job (Mounting data and shared layers)
docker run --rm \
  -v $(pwd)/shared:/app/shared \
  -v /path/to/local/slides:/data/slides \
  -v /path/to/outputs:/app/outputs \
  primaa/wsi-seg python services/wsi-segmentation/app.py /data/slides/sample.svs

```

### Local Environment (uv / pip)

If running locally, ensure system dependencies for WSI reading are installed (e.g., `libopenslide0` on Ubuntu or `openslide` via Homebrew on macOS).

```bash
# Create and activate virtual environment
python -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python services/wsi-segmentation/app.py /path/to/slide.mrxs

```



## Configuration

The system is flexible and easily configurable without code changes. Configurations are validated via Pydantic at startup to catch errors early.

Modify `services/wsi-segmentation/core/default.yaml` to adjust:

* `model_path`: Location of the `.pt` file.
* `target_mpp`: Default is 0.88 (10x magnification).
* `batch_size`: Inference batch size.
* `overlap`: Patch overlap to reduce boundary artifacts.

Two environment variables can override config without editing files:
- `MODEL_PATH` — path to the model
- `MODEL_DEVICE` — `cpu` or `cuda`

### Usage

```
Usage: python run.py [OPTIONS] INPUT_PATH

  Memory-efficient lesion segmentation pipeline for Whole Slide Images.

Arguments:
  INPUT_PATH  Path to a WSI file or a directory containing WSI files.

Options:
  -c, --config PATH       YAML configuration file [default: config/default.yaml]
  -m, --model PATH        Override model path
  --device TEXT           Override device: cpu or cuda
  -b, --batch-size INT    Override inference batch size
  -o, --output PATH       Override output directory
  --overlay               Also save a QC overlay image
```


## Extensibility & Service Integration

This platform is not just a single-purpose pipeline; it is designed as a foundational **Machine Learning Platform**. Because we have decoupled the domain logic from the global platform utilities, integrating a completely new AI service requires minimal boilerplate.

### Example: Adding a New Service

Imagine Primaa needs to deploy a new **Cellular Classifier** alongside the WSI Lesion Segmenter.

Instead of building a new project from scratch, you simply create a new directory: `services/cellular-classifier/`. This new service can immediately inherit the platform's robust architecture

### The `shared/` vs `layers/` Architecture

You may notice that the `shared/` utilities (like `logger` and `monitoring`) currently appear to be copied inside the `services/wsi-segmentation/layers/` directory.

**This is a deliberate choice for local testing and Proof-of-Concept (PoC) portability.** Currently, duplicating these files allows the `wsi-segmentation` service to be built and tested completely in isolation on a local machine without complex volume-mounting gymnastics.

**In a real Production Environment:**
This duplication is eliminated to strictly enforce the DRY (Don't Repeat Yourself) principle and maximize code reusability. On deployment, the global `shared/` directory acts as the single source of truth. It is injected into the individual microservices via:

* **Docker Volume Mounts** at runtime (`-v ./shared:/app/layers`).
* or a **Git Submodules** pulling from a central `primaa-core-libs` repository during the CI/CD build phase.



## Future Roadmap (Platform Scaling)

Because this architecture is already logically decoupled, transitioning to a massive horizontal scale requires minimal code rewrites:

1. **Message Broker Integration:** Inject Redis or RabbitMQ between the `reader`, `inference`, and `writer` modules.
2. **Horizontal Pod Autoscaling:** Deploy the `inference` module as an independent Kubernetes deployment. If a massive 100GB slide is ingested, the cluster can spin up 10 inference pods to process the tile queue in parallel.
3. **Distributed Object Storage:** Shift from local volumes to pulling/pushing tiles from remote storage like S3 or Google Cloud Storage.

```
