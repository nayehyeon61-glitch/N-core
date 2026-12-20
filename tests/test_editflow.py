"""The edit model over expression tokens: the loss, the sampler and the pieces of the "+" version (design.md §63)."""
import numpy as np
import torch

from ncore.discovery import editflow as EF
from ncore.discovery import grammar as G


def _loop_loss(net, pairs, cond, rng):
    """The loss as it was first written (a loop over the edits), for the same random numbers."""
    B = len(pairs)
    s = torch.tensor(rng.uniform(0, 0.999, B), dtype=torch.float32)
    k = EF.kappa(s).numpy()
    xs, targets = [], []
    for b, (x0, x1) in enumerate(pairs):
        z0, z1 = EF.align(x0, x1)
        take = rng.random(len(z0)) < k[b]
        zt = [z1[i] if take[i] else z0[i] for i in range(len(z0))]
        x, edits, pos = [], [], 0
        for a, t in zip(zt, z1):
            if a != EF.EPS:
                x.append(a)
            if a == t:
                pos += a != EF.EPS
                continue
            edits.append(("ins", pos, t) if a == EF.EPS else ("del", pos, None) if t == EF.EPS else ("sub", pos, t))
            pos += a != EF.EPS
        xs.append(x[: net.max_len])
        targets.append(edits)
    N = max(1, max(len(x) for x in xs))
    X, M = torch.full((B, N), net.pad, dtype=torch.long), torch.zeros(B, N, dtype=torch.bool)
    for b, x in enumerate(xs):
        X[b, : len(x)] = torch.tensor(x, dtype=torch.long)
        M[b, : len(x)] = True
    ld, ls, lqs, li, lqi = net(X, M, s, cond)
    gm = torch.cat([torch.ones(B, 1, dtype=torch.bool), M], 1)
    total = (ld + ls).masked_fill(~M, 0).sum(1) + li.masked_fill(~gm, 0).sum(1)
    logp = torch.zeros(B)
    for b, edits in enumerate(targets):
        for kind, p, t in edits:
            if p > N or (kind != "ins" and p >= N):
                continue
            if kind == "ins":
                logp[b] = logp[b] + torch.log(li[b, p] + 1e-8) + lqi[b, p, t]
            elif kind == "del":
                logp[b] = logp[b] + torch.log(ld[b, p] + 1e-8)
            else:
                logp[b] = logp[b] + torch.log(ls[b, p] + 1e-8) + lqs[b, p, t]
    return (total - EF.kappa_rate(s) * logp).mean()


def _pairs(rng, n, nv):
    answers = [EF.ids(G.from_text(t)) for t in ("Mul(cz, Mul(q, omega_p))", "Mul(c, Lap(Ta))", "Mul(cz, Dl(Pa))")]
    out = []
    for i in range(n):
        x1 = answers[i % len(answers)]
        out.append((EF.start_of(x1, rng, nv=nv), x1))
    return out


def test_the_gathered_loss_is_the_loop_loss():
    torch.manual_seed(0)
    net = EF.EditFlowNet(n_cond=5, d=32, layers=1, heads=2)
    pairs = _pairs(np.random.default_rng(1), 12, net.nv)
    cond = torch.randn(12, 5)
    a = EF.batch_loss(net, pairs, cond, np.random.default_rng(2))
    b = _loop_loss(net, pairs, cond, np.random.default_rng(2))
    assert abs(float(a) - float(b)) < 1e-4 * abs(float(b))


def test_training_learns_to_write_the_answers_and_a_saved_model_comes_back():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = EF.EditFlowNet(n_cond=3, d=48, layers=2, heads=2)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    answers = [EF.ids(G.from_text(t)) for t in ("Mul(cz, Mul(q, omega_p))", "Mul(c, Lap(Ta))", "Mul(cz, Dl(Pa))")]
    conds = torch.eye(3)
    first = None
    for step in range(900):
        k = rng.integers(0, 3, 16)
        loss = EF.batch_loss(net, [(EF.start_of(answers[i], rng), answers[i]) for i in k], conds[k], rng)
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.5 * first
    net.eval()
    gen = torch.Generator().manual_seed(0)
    hits = sum(EF.sample(net, EF.random_tokens(rng), conds[i % 3], gen) == answers[i % 3] for i in range(30))
    assert hits >= 15  # from random tokens to the conditioned answer, most of the time

    import os
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        EF.save(net, os.path.join(d, "ef.pt"), cond_keys=["a", "b", "c"])
        net2, meta = EF.load(os.path.join(d, "ef.pt"))
    assert meta["cond_keys"] == ["a", "b", "c"] and net2.config == net.config
    x = torch.tensor([answers[0]])
    args = (x, torch.ones_like(x, dtype=torch.bool), torch.tensor([0.3]), conds[:1])
    out, out2 = net(*args), net2(*args)
    assert all(torch.allclose(u, v) for u, v in zip(out, out2))


def test_the_plus_vocabulary_holds_the_gates_and_the_draft_coupling_is_used():
    assert EF.VOCAB_PLUS[: len(G.VOCAB)] == G.VOCAB and set(G.GATES) <= set(EF.VOCAB_PLUS)
    net = EF.EditFlowNet(n_cond=2, vocab=EF.VOCAB_PLUS, **{**EF.SIZES["base"], "d": 32, "layers": 1})
    assert net.nv == len(G.VOCAB) + len(G.GATES) and net.pad == net.nv and net.bos == net.nv + 1
    gated = G.from_text("Mul(cz, Mul(Gl, Mul(q, omega_p)))")
    x1 = EF.ids(gated, EF.VOCAB_PLUS)
    assert EF.toks(x1, EF.VOCAB_PLUS) == gated
    rng = np.random.default_rng(0)
    draft = EF.ids(G.from_text("Mul(cz, Mul(q, omega_p))"), EF.VOCAB_PLUS)
    starts = [EF.start_of(x1, rng, draft=draft, nv=net.nv) for _ in range(300)]
    share = sum(s == draft for s in starts) / 300
    assert 0.23 < share < 0.43  # a third of the pairs start from the LLM's own draft
    loss = EF.batch_loss(net, [(s, x1) for s in starts[:8]], torch.zeros(8, 2), rng)
    assert torch.isfinite(loss)
    assert EF.SIZES["plus"]["d"] > EF.SIZES["base"]["d"]


def test_reward_tuner_moves_the_edit_model_towards_rewarded_answers():
    """Reward-ranked self-imitation (design.md §63.8): a model that writes A, rewarded for closeness to B, comes to
    write sequences closer to B, and the queue holds only distinct answers at or above the round's threshold."""
    import numpy as np
    import torch

    from ncore.discovery import editflow as E

    def lev(a, b):
        d = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            p, d[0] = d[0], i
            for j, y in enumerate(b, 1):
                p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
        return d[-1]

    torch.manual_seed(0)
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    net = E.EditFlowNet(2, d=48, layers=2, heads=4, max_len=12)
    A, B = [1, 2, 3], [1, 2, 4, 5]
    cond = torch.zeros(2)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(250):
        loss = E.batch_loss(net, [(E.start_of(A, rng, nv=net.nv), A) for _ in range(16)], cond.expand(16, 2), rng)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    gen = torch.Generator().manual_seed(1)

    def round_():
        xs = [E.sample(net, E.random_tokens(rng, net.nv), cond, gen, max_len=12) for _ in range(16)]
        return xs, [1 - lev(x, B) / max(len(x), len(B)) for x in xs]

    tuner = E.RewardTuner(net, lr=1e-3, queue=8, top=0.25, anchor=0.1, seed=0)
    first = None
    for _ in range(12):
        xs, r = round_()
        first = float(np.mean(r)) if first is None else first
        tuner.add([(ri, x, None, cond) for x, ri in zip(xs, r)])
        assert len({q[1] for q in tuner.queue}) == len(tuner.queue) <= 8
        tuner.step(steps=10, batch=8)
    r = round_()[1] + round_()[1]
    assert float(np.mean(r)) > first + 0.08, (first, float(np.mean(r)))
    assert 0 < float(tuner.distance()) < 1
