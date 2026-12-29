# Quark/gluon jet tagging with different parton showers

Quark and gluon jets are usually separated with models trained on simulation. Simulations do not agree on how a jet forms, so part of what a tagger learns could belong to the simulation and not to nature. I trained taggers on jets from one parton shower and tested them on jets from another to see how much they lose.

## Jets

I made 180,000 jets with Pythia 8.319, 60,000 for each of these:

- `simple`: the default Pythia shower
- `low_alpha`: the same shower with a weaker coupling, alpha_s(M_Z) = 0.118
- `vincia`: the Vincia shower, which generates the radiation differently

Quark jets come from gq -> Zq and gluon jets from qqbar -> Zg at 14 TeV. They are anti-kT jets with R = 0.4, pT between 500 and 550 GeV and |y| < 1.7. For each shower, 40,000 jets are for training, 5,000 for validation and 15,000 for testing. I checked that no jet appears twice.

## Taggers

The baseline is a logistic regression on the number of particles and the jet width. I compare it with boosted trees on six standard jet variables and with a small attention network that sees the 60 hardest particles. Network results are the mean of three training seeds.

## Results

Gluon rejection with half of the quark jets kept (higher is better):

| Trained on | Tested on | baseline | trees | attention |
|---|---|---|---|---|
| simple | simple | 16.2 | 20.5 | 26.2 |
| vincia | simple | 14.5 | 18.4 | 23.1 |
| vincia | vincia | 24.2 | 34.4 | 43.8 |
| simple | vincia | 25.3 | 29.6 | 41.5 |

![Transfer](figures/transfer.png)

Training on the other shower costs the trees and the network 5% to 14% in rejection. The AUC moves by 0.003 at most, about the size of its statistical error.

The shower used for testing has a much bigger effect. The network trained on `simple` jets rejects gluons at 26 on `simple` and at 42 on `vincia`. Before trusting a number like this for real data, one would have to know which shower describes gluon jets better.

Cuts are also fragile. I set a cut on the tree score that keeps 50% of the quark jets in `simple`. In `low_alpha` the same cut keeps 62% of them, and the share of gluon jets that pass goes from 4.9% to 8.7%. Changing the coupling moves the cut more than switching to Vincia.

Soft particles are the obvious suspect, but they are not the main cause. With only particles above 5 GeV, the trees still score higher on `vincia` (AUC 0.825 to 0.827) than on `simple` (0.813 to 0.815). And a model trained to tell the two showers apart barely can: its AUC is 0.53 for quark jets and 0.55 for gluon jets.

![Particles per jet](figures/multiplicity.png)

## Limits

All three samples use the same string hadronisation. Herwig has a different model, and I would expect a larger gap there, so that is the next thing to try. I switched off multiple parton interactions because Vincia is about seven times slower with them, and there is no pile-up or detector. The quark and gluon labels come from the hard process, which real jets do not have.

Only 170 to 330 gluon jets pass the 50% cut in the network tests, so each rejection has a statistical error of 6% to 8%. The LHC experiments have made comparisons like this before; mine is a small, controlled version.

## Running it

```
pip install -r requirements.txt
sh make_all.sh      # makes the jets, about 45 minutes on 2 cores
python run.py       # about 12 minutes
```

The numbers go to `results.json`.

If you use the jets, cite the Pythia 8.3 manual (arXiv:2203.11601) and Vincia (arXiv:2003.00702). [Pythia](https://pythia.org) is under GPL v2 or later and installs as `pythia8mc`. My code is under the MIT licence.
