"""Path helpers that treat local paths and fsspec URLs (gs://, memory://, ...) uniformly."""
import os
from pathlib import Path


def is_remote(path):
    return "://" in str(path)


def join(base, *parts):
    if is_remote(base):
        return "/".join([str(base).rstrip("/"), *[str(p).strip("/") for p in parts]])
    return str(Path(base, *parts))


def parent(path):
    return str(path).rsplit("/", 1)[0] if is_remote(path) else str(Path(path).parent)


def absolute(path):
    return str(path) if is_remote(path) else os.path.abspath(path)


def _fs(path):
    import fsspec
    return fsspec.core.url_to_fs(str(path))


def read_bytes(path):
    if not is_remote(path):
        return Path(path).read_bytes()
    fs, p = _fs(path)
    return fs.cat_file(p)


def file_size(path):
    if not is_remote(path):
        return os.path.getsize(path)
    fs, p = _fs(path)
    return fs.size(p)


def read_range(path, start, end):
    fs, p = _fs(path)
    return fs.cat_file(p, start=start, end=end)
