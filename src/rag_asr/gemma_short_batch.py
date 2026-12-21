"""Fixed-width graph replay for concurrent short audio requests."""

import logging
import queue
import threading
from concurrent.futures import Future, TimeoutError

import numpy as np

from .gemma_embed import SAMPLE_RATE


class ShortBatch:
    queue_limit = 64

    def __init__(self, graph, lock, width=8):
        self.graph = graph
        self.lock = lock
        self.width = width
        self._encode = graph.capture_short_batch(width)
        self.inbox = queue.Queue(maxsize=self.queue_limit + 1)
        self.admission = threading.Lock()
        self.closed = False
        self.worker = threading.Thread(target=self._run, daemon=True)

    def start(self):
        rng = np.random.default_rng(71)
        waves = [(rng.standard_normal(int(length * SAMPLE_RATE)) * 0.06).astype(np.float32)
                 for length in np.linspace(0.41, 2, self.width)]
        for inputs in (waves, waves[::-1], waves[-3:]):
            vectors = self._encode(inputs)
            reference = np.stack([self.graph.encode(wave) for wave in inputs])
            if vectors.shape != reference.shape:
                raise RuntimeError("unexpected short batch shape")
            with np.errstate(divide="ignore", invalid="ignore"):
                similarity = (vectors * reference).sum(axis=1) / (
                    np.linalg.norm(vectors, axis=1) * np.linalg.norm(reference, axis=1))
            if not np.isfinite(similarity).all() or similarity.min() < 0.999:
                raise RuntimeError(f"short batch differs from serial graph: {similarity.min()}")
        self.worker.start()

    def submit(self, wave):
        if len(wave) > 2 * SAMPLE_RATE:
            raise ValueError("short batch accepts at most 2 s")
        future = Future()
        with self.admission:
            if self.closed or not self.worker.is_alive() or self.inbox.qsize() >= self.queue_limit:
                raise queue.Full
            self.inbox.put_nowait((wave, future))
        try:
            return future.result(timeout=30)
        except TimeoutError:
            future.cancel()
            raise

    def close(self):
        with self.admission:
            if not self.closed:
                self.closed = True
                self.inbox.put_nowait(None)
        self.worker.join(timeout=5)
        if self.worker.is_alive():
            raise RuntimeError("short batch worker still running")

    def _run(self):
        stopping = False
        while not stopping:
            first = self.inbox.get()
            if first is None:
                return
            items = [first]
            while len(items) < self.width:
                try:
                    item = self.inbox.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    stopping = True
                    break
                items.append(item)
            items = [(wave, future) for wave, future in items if future.set_running_or_notify_cancel()]
            if not items:
                continue
            try:
                with self.lock:
                    vectors = self._encode([wave for wave, _ in items])
                if len(vectors) != len(items):
                    raise RuntimeError("incomplete vectors")
                for index, (_, future) in enumerate(items):
                    future.set_result(vectors[index])
            except Exception:
                logging.getLogger(__name__).exception("short batch failed")
                for _, future in items:
                    if not future.done():
                        future.set_exception(RuntimeError("short batch failed"))
