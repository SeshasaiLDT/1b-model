"""uint16 shard + manifest.json reader. Same format and semantics as data_pipeline/loader.py, but torch-free,
returns numpy int32, and reads local paths (memmap) or remote URLs such as gs:// (range requests)."""
import bisect
import json
import queue
import threading
import numpy as np
from . import fsio


class _RemoteShard:
    def __init__(self, path):
        self.path = path
        self.n = fsio.file_size(path) // 2

    def __len__(self):
        return self.n

    def __getitem__(self, s):
        return np.frombuffer(fsio.read_range(self.path, 2 * s.start, 2 * s.stop), dtype="<u2")


class TokenStream:
    def __init__(self, manifest, split, domain=None):
        entries = json.loads(fsio.read_bytes(manifest))[split]
        if domain is not None:
            entries = entries[domain]
        root = fsio.parent(manifest)
        self.arrays = []
        for e in entries:
            path = fsio.join(root, e["file"])
            self.arrays.append(_RemoteShard(path) if fsio.is_remote(path) else np.memmap(path, dtype="<u2", mode="r"))
        self.ends = [0]
        for arr, e in zip(self.arrays, entries):
            if len(arr) != e["tokens"]:
                raise ValueError("Shard size mismatch")
            self.ends.append(self.ends[-1] + len(arr))
        self.cursor = 0

    def batch(self, batch, seq):
        n = batch * seq
        if self.cursor + n + 1 > self.ends[-1]:
            raise EOFError("Corpus exhausted; wrapping forbidden")
        pos, remaining, chunks = self.cursor, n + 1, []
        while remaining:
            i = bisect.bisect_right(self.ends, pos) - 1
            offset = pos - self.ends[i]
            take = min(remaining, len(self.arrays[i]) - offset)
            chunks.append(self.arrays[i][offset:offset + take])
            pos += take
            remaining -= take
        a = np.concatenate(chunks).astype(np.int32)
        self.cursor += n
        return a[:-1].reshape(batch, seq), a[1:].reshape(batch, seq)


class Prefetcher:
    """Reads (and device-places) the next optimizer-step batches on a thread while the device computes.
    Yields (x, y) shaped [accum, micro_global, seq]. The stream cursor is NOT the resume cursor: that is always
    step * tokens_per_step, which is what gets checkpointed."""
    def __init__(self, stream, plan, seq, steps, sharding=None, depth=2):
        self.q = queue.Queue(maxsize=max(1, depth))
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(stream, plan, seq, steps, sharding), daemon=True)
        self.thread.start()

    def _put(self, item):
        while not self.stop.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def _run(self, stream, plan, seq, steps, sharding):
        import jax
        try:
            for _ in range(steps):
                x, y = stream.batch(plan.sequences, seq)
                shape = (plan.accum, plan.micro_global, seq)
                x, y = x.reshape(shape), y.reshape(shape)
                if sharding is not None:
                    x, y = jax.device_put(x, sharding), jax.device_put(y, sharding)
                self._put((x, y))
        except BaseException as e:  # surfaced to the training loop
            self._put(e)

    def __next__(self):
        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
