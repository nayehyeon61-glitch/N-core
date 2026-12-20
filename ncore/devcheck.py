"""Find what would break when the core runs on a GPU, on a machine without one (design.md §64).

On a GPU every tensor the model holds and every input it is given live on the device. Code that makes a tensor
without saying where (``torch.tensor(…)``, ``torch.from_numpy``, ``torch.zeros(n)``) makes it on the CPU, and the
first operation that meets a device tensor fails; ``.numpy()`` of a device tensor fails too. On the CPU nothing of this
shows. ``DeviceCheck`` follows the tensors instead: the model's parameters and buffers and the inputs are marked as
"on the device", every result of an operation with a marked argument is marked, a creation that names a device is
marked, and an operation that meets a marked tensor and an unmarked one with at least one element per dimension
(0-d CPU scalars are allowed by CUDA as well) is recorded with the line of ncore that made it.

    with DeviceCheck(models=[m], inputs=[x0]) as chk:
        fc.run(x0, t0, 1)
    print(chk.report())
"""
from __future__ import annotations

import traceback
import weakref
from collections import Counter

import torch
from torch.overrides import TorchFunctionMode

_CREATE = {"tensor", "as_tensor", "zeros", "ones", "full", "empty", "arange", "linspace", "logspace", "eye", "rand",
           "randn", "randint", "randperm", "normal", "complex", "polar", "from_numpy", "zeros_like", "ones_like",
           "full_like", "empty_like", "rand_like", "randn_like"}
_HOST = {"numpy", "__array__"}  # fail on a device tensor
_OK_MIX = {"__getitem__", "index_select", "__setitem__", "to", "type_as", "copy_", "cpu"}  # moves, and CPU index
# tensors, which CUDA indexing accepts
_LEAVE = {"cpu", "numpy", "tolist", "item"}  # results that are on the host


def _names_device(args, kwargs) -> bool:
    """A ``.to(…)`` call that names a device object (``x.to(model.device())``, ``x.to(dev)``) or a tensor
    (``x.to(ref)``): the code moves x to where the model is. ``.to("cpu")`` and dtype-only calls do not count."""
    for v in list(args) + [kwargs.get("device")]:
        if isinstance(v, torch.device):
            return True
    return False


class DeviceCheck(TorchFunctionMode):
    def __init__(self, models=(), inputs=(), root: str = "N-core"):
        super().__init__()
        self.marked: dict[int, weakref.ref] = {}
        self.sites: Counter = Counter()
        self.host: Counter = Counter()
        self.root = root
        self._models = list(models)
        self.gen: Counter = Counter()
        self._paused = 0
        for m in models:
            self.add_model(m, wrap=False)
        for x in inputs:
            for t in (x.values() if isinstance(x, dict) else [x]):
                if isinstance(t, torch.Tensor):
                    self.mark(t)

    def add_model(self, m, wrap: bool = True):
        """Mark what ``Module.to`` moves (a tensor kept as a plain attribute stays on the CPU and shows up), and the
        model's own move of its inputs (``RiemannianGCM.on_device``), a no-op without a GPU: mark what it returns."""
        for t in list(m.parameters()) + list(m.buffers()):
            self.mark(t)
        if m not in self._models:
            self._models.append(m)
        if wrap:
            self._wrap(m)

    def _wrap(self, m):
        if hasattr(m, "on_device") and not hasattr(m, "_devcheck_orig"):
            m._devcheck_orig = m.on_device

            def wrapped(d, _orig=m._devcheck_orig):
                out = _orig(d)
                for v in (out or {}).values():
                    self.mark(v)
                return out

            m.on_device = wrapped

    def watch_forecasters(self):
        """Every ``Forecaster`` built from now on gives its worlds to the check (for whole scripts)."""
        from ncore import forecast

        orig = forecast.Forecaster.__init__
        chk = self

        def init(fc, *a, **k):
            orig(fc, *a, **k)
            if getattr(fc, "host_only", False):  # Forecaster(device="cpu"): kept on the host on purpose
                return
            for m in fc.models.values():
                chk.add_model(m)

        forecast.Forecaster.__init__ = init
        self._restore = (forecast.Forecaster, orig)

    def __enter__(self):
        for m in self._models:
            self._wrap(m)
        # ``Module.to(device)`` of a module built after the check started (an equation, a training net): on the CPU a
        # no-op, on a GPU the move. A device object (not the string "cpu", which code uses to leave the device)
        # marks what the module holds.
        chk, orig = self, torch.nn.Module.to

        def module_to(m, *a, **k):
            out = orig(m, *a, **k)
            if _names_device(a, k):
                for t in list(m.parameters()) + list(m.buffers()):
                    chk.mark(t)
            return out

        torch.nn.Module.to = module_to
        self._module_to = orig
        # a file read rebuilds its tensors with an explicit device="cpu": they are host data, not device tensors
        load = torch.load

        def quiet_load(*a, **k):
            chk._paused += 1
            try:
                return load(*a, **k)
            finally:
                chk._paused -= 1

        torch.load = quiet_load
        self._load = load
        return super().__enter__()

    def __exit__(self, *exc):
        torch.nn.Module.to = self._module_to
        torch.load = self._load
        if getattr(self, "_restore", None):
            self._restore[0].__init__ = self._restore[1]
        for m in self._models:
            if hasattr(m, "_devcheck_orig"):
                m.on_device = m._devcheck_orig
                del m._devcheck_orig
                del m.on_device
        return super().__exit__(*exc)

    def mark(self, t):
        if isinstance(t, torch.Tensor):
            k = id(t)

            def gone(r, k=k, marked=self.marked):  # drop the entry with the tensor (a long run marks millions)
                if marked.get(k) is r:
                    del marked[k]

            self.marked[k] = weakref.ref(t, gone)

    def is_marked(self, t) -> bool:
        r = self.marked.get(id(t))
        return r is not None and r() is t

    def _where(self, stack=None) -> str:
        stack = traceback.extract_stack() if stack is None else stack
        for fr in reversed(stack):
            if f"/{self.root}/" in fr.filename and "devcheck" not in fr.filename:
                return f"{fr.filename.split('/' + self.root + '/')[-1]}:{fr.lineno}  {fr.line}"
        for fr in reversed(stack):  # outside the repository: the innermost frame that is not torch's or ours
            if "devcheck" not in fr.filename and "/torch/" not in fr.filename:
                return f"{fr.filename}:{fr.lineno}  {fr.line}"
        return "?"

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self._paused:
            return func(*args, **kwargs)
        name = getattr(func, "__name__", str(func))
        flat = []

        def walk(a):
            if isinstance(a, torch.Tensor):
                flat.append(a)
            elif isinstance(a, (list, tuple)):
                for b in a:
                    walk(b)
            elif isinstance(a, dict):
                for b in a.values():
                    walk(b)

        walk(args)
        walk(kwargs)
        marked = [t for t in flat if self.is_marked(t)]
        if kwargs.get("generator") is not None and "device" in kwargs:
            # a seeded draw that names a device: on a GPU the device is cuda and a CPU generator cannot draw there
            # (ncore.stochastic.rng draws where the generator is and moves the result)
            st = traceback.extract_stack()
            if not any(fr.filename.endswith("stochastic/rng.py") for fr in st):
                self.gen[f"{name}: {self._where(st)}"] += 1
        if marked and name in _HOST:
            self.host[self._where()] += 1
        if marked and name not in _OK_MIX:
            loose = [t for t in flat if not self.is_marked(t) and t.dim() > 0]
            if loose:
                self.sites[f"{name}: {self._where()}"] += 1
        out = func(*args, **kwargs)
        if name == "cpu" and isinstance(out, torch.Tensor) and any(out is t for t in flat):
            out = out.view_as(out)  # on a CPU-only machine .cpu() returns the tensor itself; on a GPU a host copy
        give = ((bool(marked) and name not in _LEAVE) or (name in _CREATE and kwargs.get("device") is not None)
                or (name == "to" and _names_device(args[1:], kwargs)))
        if give:
            walk_out = []

            def collect(o):
                if isinstance(o, torch.Tensor):
                    walk_out.append(o)
                elif isinstance(o, (list, tuple)):
                    for p in o:
                        collect(p)
                elif isinstance(o, dict):
                    for p in o.values():
                        collect(p)

            collect(out)
            for o in walk_out:
                self.mark(o)
            if name in ("__setitem__", "copy_") and args and isinstance(args[0], torch.Tensor):
                self.mark(args[0])
        return out

    def report(self) -> str:
        lines = [f"{n:6d}  {s}" for s, n in self.sites.most_common()]
        lines += [f"{n:6d}  numpy of a device tensor: {s}" for s, n in self.host.most_common()]
        lines += [f"{n:6d}  CPU generator, device draw: {s}" for s, n in self.gen.most_common()]
        return "\n".join(lines) if lines else "no device mixing found"
