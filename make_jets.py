"""Make quark and gluon jets with Pythia 8 and different parton showers.

    python make_jets.py simple 7500 1
    (sample name, jets per class, random seed)

simple:    the default Pythia shower
low_alpha: the same shower with a weaker coupling, alpha_s(M_Z) = 0.118
vincia:    the Vincia antenna shower, a different way to do the radiation

Quark jets come from  g q -> Z q,  gluon jets from  q qbar -> Z g.
The Z decays to neutrinos, so it adds nothing to the jet.
Multiple parton interactions are off: it makes Vincia 7 times faster, and
the comparison is then only about the shower. Hadronisation is the same
string model everywhere.
"""
import sys
import numpy as np
import pythia8mc as pythia8

SAMPLES = {
    "simple": ["PartonShowers:model = 1"],
    "low_alpha": ["PartonShowers:model = 1", "TimeShower:alphaSvalue = 0.118"],
    "vincia": ["PartonShowers:model = 2"],
}
PROCESS = {1: "WeakBosonAndParton:qg2gmZq", 0: "WeakBosonAndParton:qqbar2gmZg"}
PT_MIN, PT_MAX, R, MAX_PART = 500, 550, 0.4, 150


def generator(shower, process, seed):
    p = pythia8.Pythia("", False)
    for line in ("Print:quiet = on", "Beams:eCM = 14000.", f"{process} = on",
                 "PhaseSpace:pTHatMin = 470.", "PhaseSpace:pTHatMax = 620.",
                 "WeakZ0:gmZmode = 2", "23:onMode = off", "23:onIfAny = 12 14 16",
                 "PartonLevel:MPI = off", *SAMPLES[shower],
                 "Random:setSeed = on", f"Random:seed = {seed}"):
        if not p.readString(line):
            raise SystemExit("bad setting: " + line)
    if not p.init():
        raise SystemExit("Pythia did not start")
    return p


def jets(shower, label, n, seed):
    p = generator(shower, PROCESS[label], seed)
    # anti-kT, R = 0.4, neutrinos left out
    finder = pythia8.SlowJet(-1, R, PT_MIN, 5.0, 2, 1)
    out = np.zeros((n, MAX_PART, 4), np.float32)   # pT, y, phi, particle id
    i = tried = 0
    while i < n:
        if not p.next():
            continue
        tried += 1
        finder.analyze(p.event)
        if finder.sizeJet() == 0:
            continue
        if not (PT_MIN < finder.pT(0) < PT_MAX and abs(finder.y(0)) < 1.7):
            continue
        parts = [(q.pT(), q.y(), q.phi(), q.id())
                 for q in (p.event[int(k)] for k in finder.constituents(0))]
        parts = np.array(sorted(parts, reverse=True)[:MAX_PART])
        parts[:, 1] -= finder.y(0)                 # centre on the jet axis
        parts[:, 2] = (parts[:, 2] - finder.phi(0) + np.pi) % (2 * np.pi) - np.pi
        out[i, :len(parts)] = parts
        i += 1
    print(f"{shower} label {label}: {n} jets from {tried} events", flush=True)
    return out


if __name__ == "__main__":
    shower, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    X = np.concatenate([jets(shower, 1, n, 2 * seed), jets(shower, 0, n, 2 * seed + 1)])
    y = np.repeat([1, 0], n).astype(np.int8)       # quark = 1, gluon = 0
    order = np.random.default_rng(seed).permutation(len(y))
    np.savez_compressed(f"data/{shower}_{seed}.npz", X=X[order], y=y[order])
