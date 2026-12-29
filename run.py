"""Train on one shower, test on the others. Saves results.json and figures."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from models import Attention, Simple, Trees, features

FILES = {"simple": (1, 2, 3, 4), "low_alpha": (10, 20, 30, 40), "vincia": (100, 200, 300, 400)}


def load(sample):
    """Files 1-3 (minus 5000 jets) train, 5000 validate, file 4 is the test."""
    d = [np.load(f"data/{sample}_{s}.npz") for s in FILES[sample]]
    X = np.concatenate([f["X"] for f in d[:3]])
    y = np.concatenate([f["y"] for f in d[:3]])
    return {"train": (X[:-5000], y[:-5000]), "val": (X[-5000:], y[-5000:]),
            "test": (d[3]["X"], d[3]["y"])}


def rejection(y, s, eff=0.5):
    """1 / (gluon share kept) when half of the quarks are kept."""
    fpr, tpr, _ = roc_curve(y, s)
    return 1 / np.interp(eff, tpr, fpr)


data = {s: load(s) for s in FILES}
seen = [j.tobytes() for s in FILES for part in data[s] for j in data[s][part][0][:, :3]]
results = {"n_train": len(data["simple"]["train"][1]), "n_test": len(data["simple"]["test"][1]),
           "duplicate_jets": len(seen) - len(set(seen))}
print("training jets:", results["n_train"], " test jets:", results["n_test"],
      " duplicates:", results["duplicate_jets"])
del seen

print("\nmean of each feature      quark  gluon")
for s in FILES:
    X, y = data[s]["test"]
    f = features(X)
    results.setdefault("means", {})[s] = {
        "particles": [float(f[y == 1, 0].mean()), float(f[y == 0, 0].mean())],
        "width": [float(f[y == 1, 1].mean()), float(f[y == 0, 1].mean())]}
    for k, v in results["means"][s].items():
        print(f"  {s:10s} {k:10s} {v[0]:6.2f} {v[1]:6.2f}")

# --- 1. every training sample against every test sample ---------------------
SEEDS = (0, 1, 2)
print("\nAUC (rejection at 50% quark efficiency); attention = mean of 3 seeds")
results["matrix"] = {}
for name in ("baseline", "trees", "attention"):
    for a in FILES:
        if name == "attention" and a == "low_alpha":
            continue                               # not needed, saves time
        fits = {"baseline": lambda: [Simple()], "trees": lambda: [Trees()],
                "attention": lambda: [Attention(seed=s) for s in SEEDS]}[name]()
        fits = [m.fit(*data[a]["train"], *data[a]["val"]) for m in fits]
        line = f"  {name:9s} trained on {a:9s}"
        for b in FILES:
            X, y = data[b]["test"]
            s = [m.score(X) for m in fits]
            auc = [roc_auc_score(y, v) for v in s]
            rej = [rejection(y, v) for v in s]
            results["matrix"][f"{name}|{a}|{b}"] = {
                "auc": float(np.mean(auc)), "auc_seed_std": float(np.std(auc)),
                "rejection": float(np.mean(rej))}
            line += f" | {b}: {np.mean(auc):.3f} ({np.mean(rej):.1f})"
        print(line, flush=True)

# statistical error of one AUC from the finite test sample
rng = np.random.default_rng(0)
X, y = data["simple"]["test"]
s = Trees().fit(*data["simple"]["train"]).score(X)
boot = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(200))]
results["auc_stat_error"] = float(np.std(boot))
print(f"  statistical error of one AUC: {np.std(boot):.4f}")

# --- 2. does the threshold survive? ------------------------------------------
print("\ntrees trained on simple, cut set to keep 50% of the simple quarks:")
m = Trees().fit(*data["simple"]["train"])
Xv, yv = data["simple"]["val"]
cut = np.quantile(m.score(Xv)[yv == 1], 0.5)
for b in FILES:
    X, y = data[b]["test"]
    keep = m.score(X) > cut
    results.setdefault("fixed_cut", {})[b] = [float(keep[y == 1].mean()), float(keep[y == 0].mean())]
    print(f"  {b:10s} quarks kept {100*keep[y==1].mean():.1f}%   gluons kept {100*keep[y==0].mean():.1f}%")

# --- 3. are soft particles the reason? ----------------------------------------
print("\ntrees, using only particles above a pT cut")
results["soft"] = {}
for c in (0, 1, 2, 5):
    fit = {a: Trees(c).fit(*data[a]["train"]) for a in ("simple", "vincia")}
    row = {f"{a}->{b}": float(roc_auc_score(data[b]["test"][1], fit[a].score(data[b]["test"][0])))
           for a in fit for b in fit}
    results["soft"][str(c)] = row
    print(f"  pT > {c} GeV  ", "  ".join(f"{k}: {v:.3f}" for k, v in row.items()))

# --- 4. can a model tell the two showers apart? -------------------------------
print("\ntrees asked 'simple or vincia?', separately for quarks and gluons")
for label, word in ((1, "quark"), (0, "gluon")):
    part = {}
    for p in ("train", "test"):
        xs = [data[s][p][0][data[s][p][1] == label] for s in ("simple", "vincia")]
        part[p] = np.concatenate(xs), np.repeat([1, 0], [len(x) for x in xs])
    auc = float(roc_auc_score(part["test"][1], Trees().fit(*part["train"]).score(part["test"][0])))
    results.setdefault("tell_apart", {})[word] = auc
    print(f"  {word} jets: AUC {auc:.3f}")
json.dump(results, open("results.json", "w"), indent=1)

# --- figures -------------------------------------------------------------------
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "axes.axisbelow": True,
                     "font.size": 11, "savefig.dpi": 160})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
bins = np.arange(0, 91, 3)
for ax, label, word in zip(axes, (1, 0), ("quark jets", "gluon jets")):
    for s, c in zip(FILES, ("#257de0", "#f47230", "#00b894")):
        X, y = data[s]["test"]
        ax.hist((X[y == label, :, 0] > 0).sum(1), bins, histtype="step", density=True,
                color=c, lw=2, label=s)
    ax.set(title=word, xlabel="particles in the jet")
axes[0].set_ylabel("share of jets per bin width")
axes[1].legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/multiplicity.png")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
names, w = ("baseline", "trees", "attention"), 0.2
pairs = [("simple", "simple"), ("vincia", "simple"), ("vincia", "vincia"), ("simple", "vincia")]
for i, ((a, b), c) in enumerate(zip(pairs, ("#257de0", "#f47230", "#00b894", "#f2a600"))):
    v = [results["matrix"][f"{n}|{a}|{b}"]["rejection"] for n in names]
    bars = ax.bar(np.arange(3) + (i - 1.5) * w, v, w - 0.02, color=c, label=f"train {a}, test {b}")
    ax.bar_label(bars, fmt="%.1f", fontsize=9)
ax.set_xticks(range(3), names)
ax.set(ylabel="gluon rejection at 50% quark efficiency")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.tight_layout(); fig.savefig("figures/transfer.png")
