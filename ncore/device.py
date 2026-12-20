"""Where the worlds run (design.md §64): ``NCORE_DEVICE`` (default cpu), and saving on the host."""
from __future__ import annotations

import os

import torch


def default_device() -> torch.device:
    return torch.device(os.environ.get("NCORE_DEVICE", "cpu"))


def host(obj):
    """The same nesting of dicts, lists and tuples with every tensor on the CPU (files are read on any machine)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu() if obj.device.type != "cpu" else obj
    if isinstance(obj, dict):
        return type(obj)((k, host(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)) and not hasattr(obj, "_fields"):
        return type(obj)(host(v) for v in obj)
    return obj


def save_host(obj, path, **kw):
    """``torch.save`` of ``host(obj)``: tables, transfers, checkpoints and samples written on a GPU load on any
    machine, and a later world moves them to its own device (an optimizer's state follows its parameters on load)."""
    torch.save(host(obj), path, **kw)
