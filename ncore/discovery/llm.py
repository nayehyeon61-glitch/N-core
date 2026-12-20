"""LLM part of the equation-discovery experiment: LoRA supervised fine-tuning on masked-term tasks and sampling.

Model: Qwen3-0.6B on CPU here (Qwen3-4B-Instruct-2507 on a GPU with ``scripts/discovery/sft_gpu.py``). Only the LoRA
weights train; the base weights and N-core stay frozen. The answer is the nested call form of grammar.py."""
from __future__ import annotations

import math
import random
import time

import os

import torch


def load(path: str, lora: str | None = None, rank: int = 16, alpha: int = 32, dtype=None, device: str | None = None):
    """Base model + LoRA. On a GPU (``device`` "cuda", the default when one is present) the base runs in bf16."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.bfloat16 if device == "cuda" else torch.float32)
    # the + version names a larger adapter once for every script that loads it (a saved adapter fits only its rank)
    rank = int(os.environ.get("NCORE_LORA_RANK", rank))
    alpha = int(os.environ.get("NCORE_LORA_ALPHA", 2 * rank if "NCORE_LORA_RANK" in os.environ else alpha))
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    if lora:
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, torch.load(lora, map_location=device))
    return tok, model


def save_lora(model, path: str):
    from peft import get_peft_model_state_dict
    torch.save(get_peft_model_state_dict(model), path)


def encode(tok, prompt: str, answer: str | None, max_len: int = 512):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    if answer is None:
        return torch.tensor(p)
    a = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return torch.tensor(ids), torch.tensor(labels)


def sft(tok, model, examples: list[tuple[str, str]], epochs: float = 1.0, lr: float = 1e-4, batch: int = 8,
        log=print, seed: int = 0, max_seconds: float | None = None, micro: int = 2,
        checkpointing: bool = False):
    """LoRA SFT (AdamW, linear warm-up 5 %, cosine decay). ``examples`` = [(prompt, answer)]."""
    rnd = random.Random(seed)
    data = [encode(tok, p, a) for p, a in examples]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    n_steps = max(1, int(math.ceil(len(data) * epochs / batch)))
    warm = max(1, n_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(k, n_steps) / n_steps)))
    if checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.train()
    order, t0, hist = [], time.time(), []
    for step in range(n_steps):
        if len(order) < batch:
            order += rnd.sample(range(len(data)), len(data))
        idx, order = order[:batch], order[batch:]
        loss = 0.0
        for k0 in range(0, len(idx), micro):  # micro-batches, gradients accumulated (memory)
            sub = idx[k0:k0 + micro]
            L = max(len(data[i][0]) for i in sub)
            ids = torch.full((len(sub), L), tok.pad_token_id or 0)
            lab = torch.full((len(sub), L), -100)
            att = torch.zeros((len(sub), L), dtype=torch.long)
            for b, i in enumerate(sub):
                x, y = data[i]
                ids[b, : len(x)], lab[b, : len(y)], att[b, : len(x)] = x, y, 1
            dev = next(model.parameters()).device
            part = answer_loss(model, ids.to(dev), att.to(dev), lab.to(dev)) * len(sub) / len(idx)
            part.backward()
            loss = loss + part.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        hist.append(float(loss))
        if step % 10 == 0 or step == n_steps - 1:
            log(f"sft step {step + 1}/{n_steps} loss {sum(hist[-10:]) / len(hist[-10:]):.4f} ({time.time() - t0:.0f} s)")
        if max_seconds and time.time() - t0 > max_seconds:
            log(f"sft stopped at the time budget, step {step + 1}")
            break
    model.eval()
    return hist


def answer_loss(model, ids, att, lab):
    """Causal-LM loss on the answer tokens only, with the vocabulary projection only at those positions (the full
    [B, N, 151k] logits of Qwen3 do not fit next to the core in 15 GB)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    sel = y != -100
    logits = base.lm_head(h[sel])
    return torch.nn.functional.cross_entropy(logits.float(), y[sel])


@torch.no_grad()
def generate(tok, model, prompt: str, n: int, temperature: float = 0.8, top_p: float = 0.95, max_new: int = 80,
             seed: int = 0) -> list[str]:
    torch.manual_seed(seed)
    x = encode(tok, prompt, None)[None].to(next(model.parameters()).device)
    out = model.generate(input_ids=x.repeat(n, 1), attention_mask=torch.ones_like(x).repeat(n, 1), do_sample=True,
                         temperature=temperature, top_p=top_p, max_new_tokens=max_new, pad_token_id=tok.eos_token_id)
    return [tok.decode(o[x.shape[1]:], skip_special_tokens=True).strip().split("\n")[0] for o in out]
