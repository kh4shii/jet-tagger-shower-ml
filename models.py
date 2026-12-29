"""Jet features and the three taggers. A high score means 'quark'."""
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

CHARGED = [11, 13, 211, 321, 2212, 3112, 3222, 3312, 3334]


def features(X, min_pt=0.0):
    """Six classic jet numbers from the particles above min_pt (GeV)."""
    pt = np.where(X[..., 0] > min_pt, X[..., 0], 0)
    z = pt / np.maximum(pt.sum(1, keepdims=True), 1e-6)
    dr = np.hypot(X[..., 1], X[..., 2]) / 0.4
    charged = np.isin(np.abs(X[..., 3]), CHARGED)
    return np.column_stack([
        (pt > 0).sum(1),                     # number of particles
        (z * dr).sum(1),                     # width
        ((pt > 0) & charged).sum(1),         # number of charged particles
        np.sqrt((z**2).sum(1)),              # pT spread, high if few carry all
        (z * np.sqrt(dr)).sum(1),            # width with more weight at the core
        z.max(1)])                           # share of the hardest particle


class Simple:
    """Baseline: logistic regression on particle count and width."""
    def fit(self, X, y, *_):
        self.m = make_pipeline(StandardScaler(), LogisticRegression())
        self.m.fit(features(X)[:, :2], y)
        return self

    def score(self, X):
        return self.m.decision_function(features(X)[:, :2])


class Trees:
    """Boosted trees on all six numbers."""
    def __init__(self, min_pt=0.0):
        self.min_pt = min_pt

    def fit(self, X, y, *_):
        self.m = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        self.m.fit(features(X, self.min_pt), y)
        return self

    def score(self, X):
        return self.m.decision_function(features(X, self.min_pt))


class Net(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(5, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(
            dim, 4, 64, dropout=0.0, batch_first=True, norm_first=True) for _ in range(2)])
        self.weight = nn.Linear(dim, 1)      # how much each particle counts
        self.out = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, empty):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=empty)
        w = self.weight(h).squeeze(-1).masked_fill(empty, -1e9).softmax(1)
        return self.out((w[..., None] * h).sum(1)).squeeze(-1)


class Attention:
    """Small attention network on the 60 hardest particles of the jet."""
    def __init__(self, epochs=8, seed=0, n_part=60):
        self.epochs, self.seed, self.n_part = epochs, seed, n_part

    def prepare(self, X):
        X = X[:, :self.n_part]
        pt, y, phi = X[..., 0], X[..., 1], X[..., 2]
        empty = pt <= 0
        charged = np.isin(np.abs(X[..., 3]), CHARGED)
        safe = np.maximum(pt, 1e-3)
        x = np.stack([np.log(safe) / 3, y * 5, phi * 5, np.hypot(y, phi) * 5, charged], -1)
        x[empty] = 0
        return torch.tensor(x, dtype=torch.float32), torch.tensor(empty)

    def fit(self, X, y, X_val, y_val):
        torch.manual_seed(self.seed)
        self.net = Net()
        opt = torch.optim.AdamW(self.net.parameters(), 1e-3)
        loss = nn.BCEWithLogitsLoss()
        x, e = self.prepare(X)
        y = torch.tensor(y, dtype=torch.float32)
        steps = self.epochs * (len(x) // 256 + 1)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
        y_val = torch.tensor(y_val, dtype=torch.float32)
        best = np.inf
        for _ in range(self.epochs):
            self.net.train()
            for b in torch.randperm(len(x)).split(256):
                opt.zero_grad()
                loss(self.net(x[b], e[b]), y[b]).backward()
                opt.step()
                plan.step()
            val = loss(torch.tensor(self.score(X_val)), y_val).item()
            if val < best:                   # keep the best epoch
                best = val
                keep = {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(keep)
        return self

    def score(self, X):
        self.net.eval()
        x, e = self.prepare(X)
        with torch.no_grad():
            return torch.cat([self.net(a, b) for a, b in
                              zip(x.split(2000), e.split(2000))]).numpy()
