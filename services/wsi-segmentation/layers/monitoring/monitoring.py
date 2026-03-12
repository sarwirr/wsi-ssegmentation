"""
Memory monitoring utilities.

Tracks and logs peak RAM usage during pipeline execution.
Useful for demonstrating memory efficiency on gigapixel images.
"""
from __future__ import annotations

import os
import time
import threading
from dataclasses import dataclass, field
from typing import Optional

import psutil

from layers.logger.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MemorySnapshot:
    timestamp: float
    rss_mb: float        # Resident Set Size (actual RAM used)
    vms_mb: float        # Virtual Memory Size


@dataclass
class MemoryReport:
    peak_rss_mb: float
    avg_rss_mb: float
    snapshots: list[MemorySnapshot] = field(default_factory=list)

    def log(self) -> None:
        logger.info(
            f"Memory report — peak RSS: {self.peak_rss_mb:.1f} MB, "
            f"avg RSS: {self.avg_rss_mb:.1f} MB"
        )


class MemoryMonitor:
    """
    Background thread that polls process memory usage at a fixed interval.

    Usage:
        with MemoryMonitor(interval=1.0) as monitor:
            run_pipeline()
        monitor.report().log()
    """

    def __init__(self, interval: float = 2.0) -> None:
        self._interval = interval
        self._snapshots: list[MemorySnapshot] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._process = psutil.Process(os.getpid())

    def __enter__(self) -> "MemoryMonitor":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        logger.debug("Memory monitor started.")

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        logger.debug("Memory monitor stopped.")

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                mem = self._process.memory_info()
                self._snapshots.append(MemorySnapshot(
                    timestamp=time.time(),
                    rss_mb=mem.rss / 1e6,
                    vms_mb=mem.vms / 1e6,
                ))
            except psutil.NoSuchProcess:
                break
            self._stop.wait(self._interval)

    def report(self) -> MemoryReport:
        if not self._snapshots:
            return MemoryReport(peak_rss_mb=0, avg_rss_mb=0)
        rss_values = [s.rss_mb for s in self._snapshots]
        return MemoryReport(
            peak_rss_mb=max(rss_values),
            avg_rss_mb=sum(rss_values) / len(rss_values),
            snapshots=self._snapshots,
        )
