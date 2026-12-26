"""A forecast that goes on where the machine has stopped it (design.md §65.62).

More crosses from one day of a forecast to the next than the state that is handed out: the core goes on from its own, the annihilation reads what the last day
needed, and the members' boards, their random numbers and the records of a run lie in half a dozen objects. ``Changed`` finds it all without being told. It looks at
everything that hangs on a model when the model has been built, and later names what is no longer the same; a model built in the same way that is given these
things is the model of the interrupted run. ``Going`` keeps them in a file while a run is going on. ``in_pieces`` is for a run that is made as several side by side.
"""
from __future__ import annotations

import gc
import os
import sys
import zlib

import numpy as np
import torch


def inside(v):
    """The (name, value) pairs that lie in a container or in an object of this package, None for anything else."""
    if isinstance(v, dict):
        return list(v.items())
    if isinstance(v, (list, tuple)):
        return list(enumerate(v))
    if isinstance(v, torch.nn.Module) or type(v).__module__.partition(".")[0] == "ncore":
        return list(getattr(v, "__dict__", {}).items())
    return None


def mark(v):
    """Tells whether a value has been changed in its place."""
    if isinstance(v, torch.Tensor):
        return None if v.is_inference() else v._version
    if isinstance(v, np.ndarray) and v.flags.writeable and v.dtype != object:
        return zlib.crc32(np.ascontiguousarray(v))
    if isinstance(v, torch.Generator):
        return v.get_state().numpy().tobytes()
    if isinstance(v, np.random.Generator):
        return repr(v.bit_generator.state)
    return len(v) if isinstance(v, list) else None


class Changed:
    """What of a model is no longer as it was when this was made."""

    def __init__(self, model):
        self.model, self.first = model, {}
        self._each(lambda path, v: self.first.update({path: (v, mark(v))}) or True)

    def _each(self, see):
        """Calls ``see(path, value)`` for everything that hangs on the model, each object once; goes on into those for which it is true."""
        done = set()

        def look(v, path):
            its = None if id(v) in done else inside(v)
            if its is not None:
                done.add(id(v))
                for name, u in its:
                    if see((*path, name), u):
                        look(u, (*path, name))

        look(self.model, ())

    def now(self) -> dict:
        """{path: (value, whether the old value has been changed in its place)}."""
        out = {}

        def see(path, v):
            was, m = self.first.get(path, (out, None))
            if was is v and m == mark(v):
                return True
            out[path] = (v, was is v and not isinstance(v, list))
            return False

        self._each(see)
        return out

    def put(self, changes: dict):
        """Makes the model what it was when ``now`` gave the ``changes``."""
        for path, (v, in_place) in changes.items():
            box = self.model
            for name in path[:-1]:
                box = box[name] if isinstance(box, (dict, list, tuple)) else vars(box)[name]
            box, name = box if isinstance(box, (dict, list, tuple)) else vars(box), path[-1]
            if not in_place:
                box[name] = v
            elif isinstance(v, torch.Tensor):
                with torch.no_grad():
                    box[name].copy_(v)
            elif isinstance(v, np.ndarray):
                box[name][...] = v
            elif isinstance(v, torch.Generator):
                box[name].set_state(v.get_state())
            else:
                box[name].bit_generator.state = v.bit_generator.state


class Going:
    """The file ``path`` of a run of ``Forecaster.run``: everything it needs to go on, written after every ``every``-th day. ``changed``: a ``Changed`` of the model, made
    before any run has touched it; ``more``: lists that the caller fills from day to day; ``tag``: what the run is. ``had``: what was found, None if there is no file
    of this run."""

    def __init__(self, path: str, every: int, changed: Changed, tag, more: dict | None = None):
        self.path, self.every, self.changed, self.tag, self.more = path, int(every), changed, tag, more or {}
        z = torch.load(path, map_location="cpu", weights_only=False) if os.path.exists(path) else None
        self.had = z if z is not None and z["tag"] == tag else None

    def back(self) -> dict | None:
        """What ``day`` was given last, with the model and the lists made as they were then; None if there is nothing."""
        z, self.had = self.had, None
        if z is None:
            return None
        self.changed.put(z["model"])
        for k, v in self.more.items():
            v[:] = z["more"][k]
        torch.set_rng_state(z["random"])
        return z["run"]

    def day(self, k: int, days: int, **run):
        """To be called after each day with what the run holds."""
        if k % self.every or k == days:
            return
        torch.save({"tag": self.tag, "model": self.changed.now(), "more": self.more, "random": torch.get_rng_state(), "run": {"k": k, **run}}, self.path + ".tmp")
        os.replace(self.path + ".tmp", self.path)

    def over(self):
        """The run is over: its file goes."""
        if os.path.exists(self.path):
            os.remove(self.path)


def in_pieces(out: str, names) -> tuple:
    """Goes on once for every one of the ``names``, each time in a child process, and gives it (name, OUT.q{name}), the piece and where its output belongs. The children
    share the memory of all that has been loaded before, so four pieces of a large world need little more than one; each must have one thread. What a child prints
    goes to OUT.q{name}.log, and OUT.q{name}/DONE says that it has come to its end; such a piece is not made again. The process that has called waits and ends."""
    left, bad = {}, 0
    gc.collect()
    gc.freeze()  # the collector would write into what the children share, and every written page becomes one's own
    sys.stdout.flush()
    for name in names:
        own = f"{out}.q{name}"
        if os.path.exists(os.path.join(own, "DONE")):
            continue
        os.makedirs(own, exist_ok=True)
        child = os.fork()
        if child == 0:
            with open(own + ".log", "w") as log:
                for stream in (1, 2):
                    os.dup2(log.fileno(), stream)
            return name, own
        left[child] = name, own
    while left:
        child, status = os.wait()
        name, own = left.pop(child)
        code = os.waitstatus_to_exitcode(status)
        print(f"piece {name}: {'done' if code == 0 else f'ended with {code}'}", flush=True)
        if code == 0:
            open(os.path.join(own, "DONE"), "w").close()
        bad += code != 0
    sys.exit(1 if bad else 0)
