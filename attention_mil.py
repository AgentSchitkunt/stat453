"""Learned message pooling: a gated-attention multiple-instance network (Ilse et al. 2018).

Each driver-race is a bag of messages; each message is its frozen MiniLM embedding (384)
plus its 7 emotion probabilities. The network predicts a correction to an in-fold Ridge
baseline:  y_hat = Ridge(grid, quali, pit lane, team strength) + g(pool(phi(messages))).
The control is the Ridge baseline itself, on the same 25 race-grouped folds as
train_models.grouped_cv, so the paired deltas are comparable to the other feature sets.
One fixed configuration (chosen before running); early stopping uses an inner
race-grouped validation split of the training fold, never the test fold.

Writes results/attention_mil.csv (per fold), results/attention_mil_summary.csv,
results/attention_top.csv (highest-attention 2024-25 messages).
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import t as tdist

import train_models as tm

EMO = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
HID, ATT, DROP, WD, LR, EPOCHS, PATIENCE, BATCH = 32, 16, 0.3, 1e-2, 1e-3, 200, 20, 64
torch.set_num_threads(4)


class MIL(nn.Module):
    def __init__(self, d, attention=True):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d, HID), nn.ReLU(), nn.Dropout(DROP))
        self.attention = attention
        self.V, self.U, self.w = nn.Linear(HID, ATT), nn.Linear(HID, ATT), nn.Linear(ATT, 1)
        self.out = nn.Linear(HID, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)  # starts at the Ridge baseline

    def forward(self, x, mask):
        h = self.phi(x)                                            # (B, M, HID)
        if self.attention:                                         # gated attention
            s = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        else:
            s = torch.zeros(mask.shape)
        a = torch.softmax(s.masked_fill(~mask, -1e9), dim=1)       # weights over real messages
        has = mask.any(1).float()  # a driver-race with no message in the window gets no correction
        return self.out((a.unsqueeze(-1) * h).sum(1)).squeeze(-1) * has, a


def bags(df, frac=None):
    """Padded (N, 32, 391) message tensor aligned with df rows, plus mask and message ids.
    frac: keep only messages sent before that fraction of the race (pre-start messages kept)."""
    m = pd.read_csv("data/radio_messages_clean.csv")[["id", *tm.KEYS, "ts", "transcription", "race_start", "race_end"]]
    ids = pd.read_csv("data/sbert_ids.csv")
    assert (ids.id.to_numpy() == m.id.to_numpy()).all()
    emb = np.load("data/sbert_embeddings.npy")
    emo = pd.read_csv("data/emotion_scores.csv").set_index("id").loc[m.id, EMO].to_numpy()
    feat = np.hstack([emb, emo]).astype(np.float32)
    m["row"] = np.arange(len(m))
    t = {c: pd.to_datetime(m[c], utc=True, format="mixed") for c in ("ts", "race_start", "race_end")}
    m["tau"] = (t["ts"] - t["race_start"]) / (t["race_end"] - t["race_start"])
    keep = m if frac is None else m[m.tau <= frac]
    groups = {k: g.row.to_numpy() for k, g in keep.sort_values("ts").groupby(tm.KEYS)}
    M = max(len(v) for v in groups.values())
    X = np.zeros((len(df), M, feat.shape[1]), np.float32)
    mask = np.zeros((len(df), M), bool)
    mid = np.full((len(df), M), -1)
    for i, k in enumerate(df[tm.KEYS].itertuples(index=False, name=None)):
        r = groups.get(k, np.array([], int))
        X[i, :len(r)], mask[i, :len(r)], mid[i, :len(r)] = feat[r], True, r
    return torch.tensor(X), torch.tensor(mask), mid, m


def fit_predict(X, mask, y, base, tr, te, races, seed, attention):
    """Train on tr (inner race split for early stopping), return predictions and weights on te."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_races = np.unique(races[tr])
    val_races = set(rng.choice(tr_races, len(tr_races) // 5, replace=False))
    va = tr & np.isin(races, list(val_races))
    fit = tr & ~va
    net = MIL(X.shape[-1], attention)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    yt, bt = torch.tensor(y, dtype=torch.float32), torch.tensor(base, dtype=torch.float32)
    fit_idx, va_idx = np.flatnonzero(fit), np.flatnonzero(va)
    best, best_state, wait = np.inf, None, 0
    for _ in range(EPOCHS):
        net.train()
        for b in np.array_split(rng.permutation(fit_idx), max(1, len(fit_idx) // BATCH)):
            loss = (bt[b] + net(X[b], mask[b])[0] - yt[b]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = (bt[va_idx] + net(X[va_idx], mask[va_idx])[0] - yt[va_idx]).abs().mean().item()
        if v < best - 1e-4:
            best, best_state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    te_idx = np.flatnonzero(te)
    with torch.no_grad():
        corr, a = net(X[te_idx], mask[te_idx])
    return base[te_idx] + corr.numpy(), a.numpy()


def ridge_base(df, tr):
    r = tm.models(0)["ridge"].fit(df.loc[tr, tm.BASE], df.loc[tr, "finish_position"])
    return r.predict(df[tm.BASE])  # in-fold fit; predictions for every row


def main():
    import sys
    frac = float(sys.argv[sys.argv.index("--window") + 1]) if "--window" in sys.argv else None
    tag = "" if frac is None else f"_w{frac:.2f}"
    df, _ = tm.load("data/model_table.csv", [], False)
    df = df.reset_index(drop=True)
    X, mask, mid, msgs = bags(df, frac)
    print("driver-races with a message in the window:", int(mask.any(1).sum()), flush=True)
    y = df["finish_position"].to_numpy(float)
    races = df["race_key"].to_numpy()
    rows = []
    for seed in range(5):  # same folds as train_models.grouped_cv
        fold_of = dict(zip(np.random.default_rng(seed).permutation(df["race_key"].unique()),
                           np.arange(df["race_key"].nunique()) % 5))
        fold = df["race_key"].map(fold_of).to_numpy()
        for f in range(5):
            tr, te = fold != f, fold == f
            base = ridge_base(df, tr)
            row = {"seed": seed, "fold": f, "baseline": np.abs(y[te] - base[te]).mean()}
            for name, att in (("attention", True), ("mean", False)):
                pred, _ = fit_predict(X, mask, y, base, tr, te, races, seed * 10 + f, att)
                row[name] = np.abs(y[te] - pred).mean()
            rows.append(row)
            print(row, flush=True)
    cv = pd.DataFrame(rows)
    cv.to_csv(f"results/attention_mil{tag}.csv", index=False)
    assert abs(cv.baseline.mean() - 2.378) < 0.002, cv.baseline.mean()  # same folds as Table 2

    # 2024-25 split, paired race bootstrap against the Ridge baseline
    tr, te = (df.season <= 2023).to_numpy(), (df.season >= 2024).to_numpy()
    base = ridge_base(df, tr)
    err0 = np.abs(y[te] - base[te])
    uniq = np.unique(races[te]); idx = {r: np.flatnonzero(races[te] == r) for r in uniq}
    rng = np.random.default_rng(0)
    boot = [rng.choice(uniq, len(uniq)) for _ in range(2000)]
    out = []
    for name, att in (("attention", True), ("mean", False)):
        pred, a = fit_predict(X, mask, y, base, tr, te, races, 0, att)
        diff = np.abs(y[te] - pred) - err0
        bs = [diff[np.concatenate([idx[r] for r in b])].mean() for b in boot]
        d = cv[name] - cv.baseline
        se = d.std() * np.sqrt(1 / 25 + 1 / 4)
        out.append({"model": name, "cv_mae": cv[name].mean(), "cv_std": cv[name].std(),
                    "delta": d.mean(), "dstd": d.std(), "win": (d < 0).mean(),
                    "p": 2 * tdist.sf(abs(d.mean() / se), 24), "test_mae": np.abs(y[te] - pred).mean(),
                    "test_delta": diff.mean(), "test_lo": np.percentile(bs, 2.5),
                    "test_hi": np.percentile(bs, 97.5)})
        if att:  # how peaked is attention, and which messages get it
            m_te = mask[te].numpy()
            n = m_te.sum(1)
            ent = -(np.where(m_te, a * np.log(np.clip(a, 1e-12, 1)), 0)).sum(1)
            multi = n > 1
            out[-1]["norm_entropy"] = (ent[multi] / np.log(n[multi])).mean()
            out[-1]["max_weight_x_n"] = (a.max(1)[multi] * n[multi]).mean()  # 1 = uniform
            j = np.argmax(np.where(m_te, a, -1), axis=1)
            top = pd.DataFrame({"weight": a[np.arange(len(j)), j], "n_msgs": n,
                                "id": msgs.id.to_numpy()[mid[te][np.arange(len(j)), j]]})
            top = top[top.n_msgs >= 4].merge(msgs[["id", "transcription"]], on="id")
            top.sort_values("weight", ascending=False).head(25).to_csv(f"results/attention_top{tag}.csv", index=False)
    s = pd.DataFrame(out)
    s.loc[len(s)] = {"model": "baseline", "cv_mae": cv.baseline.mean(), "cv_std": cv.baseline.std(),
                     "test_mae": err0.mean()}
    s.to_csv(f"results/attention_mil_summary{tag}.csv", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
