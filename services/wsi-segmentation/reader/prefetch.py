"""
Prefetch buffer: overlaps disk I/O with model inference using a background thread.

Without prefetching:
    [read batch] → [inference] → [read batch] → [inference] ...
    GPU/CPU sits idle during every disk read.

With prefetching:
    [read batch N] → [inference N]
          [read batch N+1] ↗         → [inference N+1]
    I/O and compute overlap, hiding read latency.

This is a pure producer/consumer queue pattern:
- Producer thread: reads patch batches from disk
- Consumer (main thread): runs inference on ready batches
"""
from __future__ import annotations

import queue
import threading
from typing import Generator, List, Optional

from layers.logger.logger import get_logger
from reader.tiler import PatchMeta, PatchTiler, TissueMask

logger = get_logger(__name__)

_SENTINEL = object()  # Signals the producer is done


class PrefetchedBatchIterator:
    """
    Wraps PatchTiler.iter_batches() with a background prefetch thread.

    Usage:
        with PrefetchedBatchIterator(tiler, batch_size=8, tissue_mask=mask) as it:
            for batch in it:
                run_inference(batch)
    """

    def __init__(
        self,
        tiler: PatchTiler,
        batch_size: int,
        tissue_mask: Optional[TissueMask] = None,
        queue_size: int = 4,  # Number of batches to buffer ahead
    ) -> None:
        self._tiler = tiler
        self._batch_size = batch_size
        self._tissue_mask = tissue_mask
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[Exception] = None

    def __enter__(self) -> "PrefetchedBatchIterator":
        self._thread = threading.Thread(target=self._produce, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        # Drain queue so producer thread can exit cleanly
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread:
            self._thread.join(timeout=10)

    def _produce(self) -> None:
        """Background thread: reads batches and puts them in the queue."""
        try:
            for batch in self._tiler.iter_batches(
                batch_size=self._batch_size,
                tissue_mask=self._tissue_mask,
            ):
                # Blocks if queue is full (backpressure)
                self._queue.put(batch)
        except Exception as e:
            self._error = e
            logger.error(f"Prefetch thread error: {e}", exc_info=True)
        finally:
            self._queue.put(_SENTINEL)  # Always signal completion

    def __iter__(self) -> Generator[List[PatchMeta], None, None]:
        while True:
            item = self._queue.get()
            if item is _SENTINEL:
                if self._error:
                    raise self._error
                break
            yield item
