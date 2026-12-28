"""One way of learning for all networks of the + version (design.md §65.75): AdamW, a warm start and a cosine down, the running mean of the
weights is what is kept, as it was when it did best on the days that are only looked at: a network that begins to know its days by heart is
not followed there. A run that is cut off goes on from its last ``.part`` file with the same lessons in the same order."""

from __future__ import annotations

import math
import os
import time

import torch
from torch import nn


def groups(net: nn.Module, decay: float):
    """Biases, gains and single vectors are not pulled toward 0."""
    much, none = [], []
    for p in net.parameters():
        if p.requires_grad:
            (much if p.dim() > 1 else none).append(p)
    return [{"params": much, "weight_decay": decay}, {"params": none, "weight_decay": 0.0}]


def rate(step: int, steps: int, warm: int, least: float = 0.01) -> float:
    if step < warm:
        return (step + 1) / warm
    return least + (1 - least) * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))


def learn(net: nn.Module, loss_of, lessons, steps: int, file: str, *, about: dict | None = None, lr: float = 3e-4, warm: int = 5000, decay: float = 0.05,
          clip: float = 1.0, mean: float = 0.9999, seed: int = 0, probe=None, probe_every: int = 5000, save_minutes: float = 15.0, log_every: int = 100, log=print) -> dict:
    """``lessons(start)``: an iterator of batches from the step ``start`` on; ``loss_of(net, batch)`` → (loss, numbers to print);
    ``probe(net)`` → (text, how much it misses), with the mean weights, now and then and at the end. Writes ``file`` = {"state": the mean weights
    of the best probe, "about", "steps", "best": its step}."""
    if os.path.exists(file):
        log(f"{file} is there")
        return torch.load(file, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True)
    dev, part = next(net.parameters()).device, file + ".part"
    cuda = dev.type == "cuda"
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(groups(net, decay), lr=lr, betas=(0.9, 0.98), fused=cuda or None)
    kept = [p.detach().clone() for p in params]
    first, warm, best = 0, max(1, min(warm, steps // 5)), {"missed": math.inf, "step": 0}
    if os.path.exists(part):
        was = torch.load(part, map_location="cpu", weights_only=False)
        if was["steps"] != steps:
            raise ValueError(f"{part} belongs to a run of {was['steps']} steps, not {steps}: finish that one or remove the file")
        net.load_state_dict(was["net"])
        opt.load_state_dict(was["opt"])
        for q, v in zip(kept, was["kept"]):
            q.copy_(v)
        first = was["step"]
        if os.path.exists(file + ".best"):
            best = {k: v for k, v in torch.load(file + ".best", map_location="cpu", weights_only=True).items() if k != "kept"}
        log(f"goes on after step {first}")
    torch.manual_seed(seed + first)
    net.train()

    def exchange():
        for p, q in zip(params, kept):
            p.data, q.data = q.data, p.data

    def looked(step):
        if probe is None:
            return
        exchange()
        net.eval()
        with torch.no_grad():
            text, missed = probe(net)
        net.train()
        exchange()
        log(f"step {step}: {text}")
        if missed < best["missed"]:
            best.update(missed=float(missed), step=step)
            torch.save({**best, "kept": [q.cpu() for q in kept]}, file + ".best.new")
            os.replace(file + ".best.new", file + ".best")

    def written(step):
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "kept": [q.cpu() for q in kept], "step": step, "steps": steps}, part + ".new")
        os.replace(part + ".new", part)

    seen, count, lost, t0, t1, begun, last = {}, 0, 0, time.time(), time.time(), time.time(), first
    step = first
    for step, batch in enumerate(lessons(first), first + 1):
        r = lr * rate(step - 1, steps, warm)
        for g in opt.param_groups:
            g["lr"] = r
        loss, told = loss_of(net, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_(params, clip)
        if bool(torch.isfinite(size)):
            opt.step()
            lost = 0
        else:  # a step that would spoil the weights is left out
            lost += 1
            if lost > 20:
                raise FloatingPointError(f"no finite step for {lost} steps in a row, last at {step}")
        a = min(mean, (1 + step) / (10 + step))
        torch._foreach_lerp_(kept, [p.detach() for p in params], 1 - a)
        for name, v in told.items():
            seen[name] = seen.get(name, 0.0) + v.detach().double()
        count += 1
        if step % log_every == 0 or step == steps:
            if cuda:
                torch.cuda.synchronize()
            pace = (step - last) / (time.time() - begun)
            log(f"step {step}/{steps}  " + "  ".join(f"{n} {float(v) / count:.4f}" for n, v in seen.items())
                + f"  lr {r:.1e}  {pace:.2f} steps/s, {(steps - step) / pace / 3600:.1f} h to go"
                + (f"  {torch.cuda.max_memory_allocated() / 2**30:.0f} GB" if cuda else ""))
            seen, count, begun, last = {}, 0, time.time(), step
        if step % probe_every == 0 and step < steps:
            looked(step)
            begun, last = time.time(), step
        if time.time() - t1 > 60 * save_minutes:
            written(step)
            t1 = time.time()
        if step >= steps:
            break
    if step < steps:
        raise ValueError(f"the lessons ended after {step} of {steps} steps")
    looked(step)
    if 0 < best["step"] < step:
        log(f"the weights of step {best['step']} did best on the days looked at: they are kept")
        for q, v in zip(kept, torch.load(file + ".best", map_location="cpu", weights_only=True)["kept"]):
            q.copy_(v)
    exchange()
    out = {"state": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "about": dict(about or {}), "steps": steps, "best": best["step"] or steps}
    torch.save(out, file + ".new")
    os.replace(file + ".new", file)
    for f in (part, file + ".best"):
        if os.path.exists(f):
            os.remove(f)
    log(f"{file}: {steps} steps ({(time.time() - t0) / 60:.1f} min)")
    return out
