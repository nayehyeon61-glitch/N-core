"""The LLM's own reading of each term as the condition of the integral structure (design.md §62).

The structure-conditioned transfer of ``ncore.discovery.eq_integral`` reads a vector per term. By default that vector
is a hand-made descriptor of the expression tree. This script makes it the LLM's embedding of the term instead, the way
Unisolver (arXiv:2405.17527) embeds an equation's symbols: the term is written into a sentence that names what its
symbols mean, the LLM's last hidden states are averaged over the tokens, and the vectors of all terms are reduced to
their leading principal components (a pool of tens of terms cannot support a 1024-dimensional condition).

    python -I scripts/discovery/term_embed.py --llm models/Qwen3-4B-Instruct-2507 --terms "Ta" "Dl(Ta)" ... \
        --out runs/discovery/term_embed.pt        # then: eq_ipinn.py --embed runs/discovery/term_embed.pt
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ncore.discovery import grammar as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="/home/user/hf/Qwen3-0.6B")
ap.add_argument("--terms", nargs="*", default=[])
ap.add_argument("--pool-json", default=None, help="PATH:KEY with a list of term texts (e.g. an exp2 summary's pool)")
ap.add_argument("--dim", type=int, default=8)
ap.add_argument("--out", required=True)
a = ap.parse_args()

terms = list(a.terms)
if a.pool_json:
    path, _, key = a.pool_json.partition(":")
    d = json.load(open(path))
    for k in key.split("."):
        d = d[k]
    terms += [t for t in d if t not in terms]
terms = list(dict.fromkeys(G.to_text(G.parse(G.from_text(t))) for t in terms))  # the grammar's own spelling
if len(terms) < 2:
    raise SystemExit("need at least two terms")

TEXT = ("A term of the temperature equation dT/dt of an atmospheric primitive-equation model. T is temperature, Ta its "
        "anomaly from the seasonal mean, Tz = dT/dln p (static stability), Tm the column mean of Ta, Pa the surface "
        "pressure anomaly, omega_p = omega/p, D the horizontal divergence, Z the relative vorticity, q the specific "
        "humidity, Lap the horizontal Laplacian and Dl the derivative along longitude. The term is: {term}")

from transformers import AutoModel, AutoTokenizer  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.llm)
model = AutoModel.from_pretrained(a.llm, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
vec = []
with torch.no_grad():
    for t in terms:
        x = tok(TEXT.format(term=t), return_tensors="pt").to(dev)
        vec.append(model(**x).last_hidden_state[0].float().mean(0).cpu())
E = torch.stack(vec).double()
E = E - E.mean(0)
U, S, _ = torch.linalg.svd(E, full_matrices=False)
k = min(a.dim, len(terms) - 1)
Z = U[:, :k] * S[:k]
Z = Z / Z.std().clamp_min(1e-12)  # the scale of the tree descriptor's entries
torch.save({t: Z[i].clone() for i, t in enumerate(terms)}, a.out)
cos = torch.nn.functional.cosine_similarity(Z[:, None], Z[None], dim=-1)
print(f"{len(terms)} terms → {k} components (variance kept {float(S[:k].square().sum() / S.square().sum()):.2f})")
for i, t in enumerate(terms):
    j = int(torch.argsort(cos[i], descending=True)[1])
    print(f"  {t}: nearest {terms[j]} (cos {float(cos[i, j]):.2f})")
