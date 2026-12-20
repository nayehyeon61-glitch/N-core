"""design.md §62.16: the fast score of a noise-structure candidate (variance of the one-day residual)."""
import torch

from ncore.discovery import grammar as G
from ncore.discovery.noise_score import NoiseFit, prompt, strip_coefficient

F64 = torch.float64


def _data(seed=0, N=60, L=3, V=300, share=0.6):
    g = torch.Generator().manual_seed(seed)
    lat = torch.asin(torch.rand(V, generator=g, dtype=F64) * 2 - 1)
    area = torch.full((V,), 1.0 / V, dtype=F64)
    s2 = (0.5 + torch.cos(lat) ** 2)[None, :] * torch.tensor([1.0, 2.0, 4.0], dtype=F64)[:, None]  # [L, V] K²

    def one(n):
        d = {k: torch.randn(n, L, V, generator=g, dtype=F64) for k in G.STATE}
        d["T"], d["p"], d["q"] = 250 + 10 * d["T"], 5e4 + 0 * d["p"], 1e-3 * d["q"].abs()
        d["omega_p"] = 1e-5 * d["omega_p"]
        true = (d["q"] * d["omega_p"]).square()
        r = true / true.mean()
        d["e"] = (s2 * ((1 - share) + share * r)).sqrt() * torch.randn(n, L, V, generator=g, dtype=F64)
        d["g_om"], d["g_rest"] = 1e-5 * d["Ta"], 1e-5 * d["Tm"]  # nothing to do with the error here
        d["doy"] = torch.zeros(n, dtype=torch.long)
        return d

    return {"fit": one(N), "val": one(N // 2), "area": area, "lat": lat}


def test_variance_fit_finds_the_state_dependent_noise():
    nf = NoiseFit(_data(), n_bands=8)
    assert nf.add("Mul(q, omega_p)") and nf.add("Mul(c, Pa)") and "Pa" not in nf.reg  # stored under the text given
    good, bad = nf.fit(["Mul(q, omega_p)"]), nf.fit(["Mul(c, Pa)"])
    assert good["gain_val"] > 20 and abs(good["share"] - 0.6) < 0.1  # milli-nats; the share that was put in
    assert abs(bad["gain_val"]) < 2 and bad["share"] < 0.05
    both = nf.fit(["Mul(q, omega_p)", "EQ_OM", "EQ_REST"])
    assert both["beta"][1] < 0.03 and both["beta"][2] < 0.03 and both["gain_val"] > good["gain_val"] - 2
    # the amplitude: g² · amp² is the variance the candidate holds, in K²
    v = (nf.sets["fit"]["q"] * nf.sets["fit"]["omega_p"]).square() * good["amp"][0] ** 2
    assert abs(float((v / nf.S2).mean()) / good["beta"][0] - 1) < 1e-6


def test_feedback_points_at_what_is_missing():
    nf = NoiseFit(_data(seed=1), n_bands=8)
    un = nf.unexplained(None)
    top = max(un["corr"].items(), key=lambda kv: abs(kv[1]))[0]
    assert top in ("q", "|omega_p|")  # the error is large where the true amplitude's factors are large
    nf.add("Mul(q, omega_p)")
    after = nf.unexplained(nf.fit(["Mul(q, omega_p)"]))
    assert abs(after["corr"]["q"]) < 0.5 * abs(un["corr"]["q"])
    text = prompt(nf, nf.fit(["Mul(q, omega_p)"]), [{"expr": "Mul(c, Mul(q, omega_p))", "val": 30.0, "size": 5}])
    assert "Noise structure so far" in text and text.endswith("Answer: ")
    assert "Mul(c, Mul(Ta, D))" not in text.split("Examples")[1]  # no strong amplitude among the format examples
    assert G.to_text(strip_coefficient(G.parse(G.from_text("Mul(cz, Mul(c, Ta))")))) == "Ta"


def test_backscatter_partner_of_a_damping_equation():
    """§62.18: an equation that relaxes the anomalies removes 2·T′²/τ of their variance per unit time; if half of it
    comes back as the one-day error's variance, the fit of the backscatter partner finds that ratio."""
    d = _data(seed=2)
    c = 1.0 / (8 * 86400.0)
    for k in ("fit", "val"):
        s = d[k]
        s["g_om"], s["g_rest"] = torch.zeros_like(s["Ta"]), -c * s["Ta"]  # a relaxation with an 8-day time scale
        g = torch.Generator().manual_seed(5 + len(s["Ta"]))
        back = 0.5 * 2 * c * 86400.0 * s["Ta"].square()  # K² in a day
        s["e"] = (0.05 + back).sqrt() * torch.randn(s["Ta"].shape, generator=g, dtype=F64)
    nf = NoiseFit(d, n_bands=8)
    assert abs(nf.fdr["removed_gross"] / (2 * c * 86400.0 * nf.fdr["anomaly_var"]) - 1) < 1e-9
    assert abs(nf.fdr["removed_net"] - nf.fdr["removed_gross"]) < 1e-12
    f = nf.fit(["EQ_BACK"])
    assert f["gain_val"] > 20 and abs(f["amp"][0] ** 2 / 2 - 0.5) < 0.05  # the backscatter ratio that was put in


def test_variance_budget_separates_damping_from_a_real_term():
    """§62.19: a relaxation of the anomalies explains part of a squared one-day residual only by shrinking them; a
    term that carries its own information keeps its gain when the part proportional to T′ is taken out."""
    from ncore.discovery.noise_score import budget_text, drift_budget, neutral_part

    d = _data(seed=3)
    g = torch.Generator().manual_seed(30)
    for k in ("fit", "val"):
        s = d[k]
        s["e0"] = -0.2 * s["Ta"] + 0.5 * s["Tm"] + 0.7 * torch.randn(s["Ta"].shape, generator=g, dtype=F64)
    nf = NoiseFit(d, n_bands=8)
    rows = {r["body"]: r for r in drift_budget(nf, ["Ta", "Tm", "Mul(Ta, Ta)", "Lap(Ta)"], ref="e0")}
    assert "Lap(Ta)" not in rows  # no mesh operators here: skipped, not an error
    ta, tm = rows["Ta"], rows["Tm"]
    # the relaxation: gain 0.2² · var(T′) = 0.04, removes 2 · 0.2 · var(T′) = 0.4 K² a day, and all of it is damping
    assert abs(ta["gain_fit"] - 0.04) < 0.01 and abs(ta["var_rate"] + 0.4) < 0.03
    assert ta["neutral_fit"] < 1e-12 and abs(ta["damping_share"] - 1) < 1e-9
    # the independent term: gain 0.5² = 0.25, kept without its T′ part, and no first-order change of the variance
    assert abs(tm["gain_fit"] - 0.25) < 0.02 and abs(tm["neutral_val"] - tm["gain_val"]) < 0.01
    assert tm["damping_share"] < 0.02 and abs(tm["var_rate"]) < 0.03
    # the projection is exact per sample and layer, and linear
    w = nf.w
    x = neutral_part(nf.sets["fit"]["Tm"].double(), nf.sets["fit"]["Ta"].double(), w)
    tac = nf.sets["fit"]["Ta"].double() - (nf.sets["fit"]["Ta"].double() * w).mean(-1, keepdim=True)
    assert float((x * tac * w).mean(-1).abs().max()) < 1e-12
    text = budget_text(list(rows.values()))
    assert "Tm (" in text and "Ta (" in text and "not counted" in text


def test_in_core_feedback_is_part_of_the_prompt_only_with_feedback():
    """§62.20: the ensemble check through the core (ens_centre.py --feedback) reaches the LLM with the fit's own."""
    nf = NoiseFit(_data(), n_bands=8)
    core = "Ensemble check through the core (4 members): spread / error of the ensemble centre on day 1: 0.89."
    assert core in prompt(nf, None, core=core)
    assert core not in prompt(nf, None, feedback=False, core=core)


def test_gated_noise_of_a_regime():
    """§62.22: with the regimes' gates a candidate can be an amplitude that acts in one regime. A variance that the
    state drives over "land" only is found by the gated amplitude, not by the amplitude everywhere; the per-day gains
    average to the fit's gain."""
    d = _data(seed=3, share=0.0)
    V = d["area"].shape[0]
    land = (torch.arange(V) % 3 == 0).double()  # a gate that the latitude bands of the stationary map cannot draw
    for k in ("fit", "val"):
        x = d[k]
        true = (x["q"] * x["omega_p"]).square()
        r = true / true.mean()
        s2 = x["e"].square().mean() * 0 + 1.0
        x["e"] = x["e"] * (1.0 + 2.0 * land * r).sqrt() * s2
    nf = NoiseFit(d, n_bands=8, gates={"Gl": land})
    assert nf.add("Mul(q, omega_p)")
    name = nf.add_gated("Mul(q, omega_p)", "Gl")
    assert name == "Mul(Gl, Mul(q, omega_p))" and nf.add_gated("Mul(q, omega_p)", "Gl") == name
    plain, gated = nf.fit(["Mul(q, omega_p)"]), nf.fit([name])
    assert gated["gain_val"] > plain["gain_val"] + 5 and gated["gain_val"] > 20
    both = nf.fit(["Mul(q, omega_p)", name])
    assert both["beta"][1] > 5 * both["beta"][0]  # the variance sits in the regime
    assert abs(float(nf.day_gain(gated).mean()) - gated["gain_val"]) < 1e-6
    assert nf.add("Mul(Gl, Mul(q, omega_p))")  # the same candidate as an expression of the grammar: the gate is in ctx
    # the LLM is told about the gates and where, by regime, the error still exceeds the noise; without gates the
    # prompt is the one it was
    un = nf.unexplained(plain)
    assert un["gates"]["land"] > un["gates"]["sea"] + 0.1 and "land, lower layers" in un["gates"]
    text = prompt(nf, plain)
    assert "Gl = land fraction" in text and "Excess error by regime: land +" in text
    assert "Gl" not in prompt(NoiseFit(_data(), n_bands=8), None)
