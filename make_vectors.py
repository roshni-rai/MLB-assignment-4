"""Build stocks.csv and managers.csv offline from data/ and external.parquet.

  python make_vectors.py              write the two tables
  python make_vectors.py --evaluate   also print the 2025 backtests
"""
import os
import sys

import numpy as np
import pandas as pd

K = 16
CUTOFF = "2026-03-02"
POP_POWER = 0.25   # damping of popular stocks, chosen on 2025 backtests
SIC_BONUS = 0.15   # added to text similarity for the same 2-digit SIC (set a priori)
TAU = 0.08         # neighbour softmax temperature (set a priori)
BETA = 1.0         # weight of the company-specific part of a new listing (set a priori)
SHRINK = 5         # holders at which a 2025 listing is half holdings, half content
Q = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
HERE = os.path.dirname(os.path.abspath(__file__))


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def load():
    read = lambda n: pd.read_csv(os.path.join(HERE, "data", n), dtype={"filing_date": str})
    h, f = read("holdings.csv"), read("filings.csv")
    c, m = read("companies.csv"), read("manager_info.csv")
    h, f = h[h.filing_date <= CUTOFF], f[f.filing_date <= CUTOFF]
    si = {s: i for i, s in enumerate(c.stock_id)}
    mi = {s: i for i, s in enumerate(m.manager_id)}
    H = {q: np.zeros((len(m), len(c))) for q in Q}
    F = {q: np.zeros(len(m), bool) for q in Q}
    for r in h.itertuples():
        H[r.quarter_end][mi[r.manager_id], si[r.stock_id]] = 1
    for r in f.itertuples():
        F[r.quarter_end][mi[r.manager_id]] = True
    return c, m, H, F


def factorise(c, H, F, quarters):
    """Rank-16 SVD of (share of reports holding the stock) / (holders+1)^0.25."""
    listed = c.listing_date.fillna("1900-01-01").values
    num = den = 0
    for q in quarters:
        seen = np.outer(F[q], listed <= q)   # investor filed and stock existed
        num = num + H[q] * seen
        den = den + seen
    Z = num / np.maximum(den, 1)
    n_holders = (Z > 0).sum(0)
    X = Z / (n_holders + 1.0) ** POP_POWER
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    U, s, V = U[:, :K], s[:K], Vt[:K].T
    sign = np.sign(V[np.abs(V).argmax(0), np.arange(K)])
    P, S = U * sign * np.sqrt(s), V * sign * np.sqrt(s)
    empty = Z.sum(1) == 0
    P[empty] = P[~empty].mean(0)
    return P, S, n_holders


def load_content(c):
    path = os.path.join(HERE, "external.parquet")
    if not os.path.exists(path):
        print("WARNING: no external.parquet. All new listings get the SAME vector "
              "(Test 2 would be 0.5). Run build_external.py first.")
        return None
    e = pd.read_parquet(path).set_index("stock_id").loc[c.stock_id]
    for (_, row), r in zip(c.iterrows(), e.itertuples()):
        if isinstance(r.filing_date, str) and r.filing_date:
            if isinstance(row.listing_date, str) and row.status == "ipo_2026":
                assert r.filing_date < row.listing_date, f"late filing for {row.stock_id}"
            else:
                assert r.filing_date <= CUTOFF, f"late filing for {row.stock_id}"
    dim = max(len(x) for x in e.embedding if x is not None)
    emb = np.array([np.zeros(dim) if x is None else np.asarray(x, float) for x in e.embedding])
    return emb, e.sic.fillna("").astype(str).str.zfill(4).str[:2].values


def neighbour_vectors(content, S, train, targets):
    """Similarity-weighted average of the trained stocks' directions.
    Centring statistics use the trained stocks only."""
    emb, sic = content
    E = unit(emb - emb[train].mean(0))
    E[np.abs(emb).sum(1) == 0] = 0

    def predict(j, pool):
        sim = E[pool] @ E[j] + SIC_BONUS * ((sic[pool] == sic[j]) & (sic[j] != "00"))
        w = np.exp((sim - sim.max()) / TAU)
        return (w / w.sum()) @ unit(S[pool])

    base = np.mean([predict(j, train[train != j]) for j in train], axis=0)
    return {j: predict(j, train[train != j]) - base for j in targets}


def stock_vectors(c, S, n_holders, content, beta=BETA, hidden=()):
    status = c.status.values
    known = n_holders > 0
    known[list(hidden)] = False
    train = np.where(known)[0]
    anchor = unit(S[known & (status == "ipo_2025H2")]).mean(0)
    out = unit(S)
    cold = np.where(~known | (status == "ipo_2025H2"))[0]
    dev = neighbour_vectors(content, S, train, cold) if content is not None else {}
    for j in cold:
        guess = unit(anchor + beta * dev.get(j, 0))
        w = n_holders[j] / (n_holders[j] + SHRINK) if known[j] else 0.0
        out[j] = unit(w * out[j] + (1 - w) * guess)
    return out


def auc(score, y):
    p, n = score[y], score[~y]
    return ((p[:, None] > n[None, :]) + 0.5 * (p[:, None] == n[None, :])).mean()


def test3(c, H, F, P, S, base, target):
    cos = unit(P) @ unit(S).T
    pool = np.where(c.listing_date.fillna("1900-01-01").values <= base)[0]
    new = (H[target] > 0) & (H[base] == 0)
    pool = pool[new[:, pool].sum(0) >= 3]
    groups = np.array_split(pool[np.argsort(H[base][:, pool].sum(0), kind="stable")], 4)
    scores = []
    for i in np.where(F[base] & F[target])[0]:
        a = []
        for g in groups:
            g = g[H[base][i, g] == 0]
            y = new[i, g]
            if len(g) >= 3 and 0 < y.sum() < len(y):
                a.append(auc(cos[i, g], y))
        if a:
            scores.append(np.mean(a))
    return np.mean(scores)


def evaluate(c, H, F, content):
    for quarters, base, target in [(Q[:2], Q[1], Q[3]), (Q[:1], Q[0], Q[2]), (Q[:3], Q[2], Q[3])]:
        P, S, _ = factorise(c, H, F, quarters)
        print(f"Test 3 sim, fit to {base}, new holdings at {target}: "
              f"{test3(c, H, F, P, S, base, target):.3f}")

    listed = c.listing_date.fillna("1900-01-01").values
    P, S, n = factorise(c, H, F, Q[:3])
    old = (c.status.values == "ipo_2025H2") & (n > 0)
    cos = unit(P) @ unit(unit(S[old]).mean(0))
    f = F[Q[3]]
    new = [j for j in np.where((listed > Q[2]) & (listed <= Q[3]))[0] if H[Q[3]][f, j].sum() >= 3]
    ys = [H[Q[3]][f, j] > 0 for j in new]
    aucs = [auc(cos[f], y) for y in ys]
    d = [(cos[f][y].mean() - cos[f][~y].mean()) /
         np.sqrt((cos[f][y].var(ddof=1) + cos[f][~y].var(ddof=1)) / 2) for y in ys]
    print(f"IPO check ({len(new)} Q4 listings, common vector): AUC {np.mean(aucs):.3f}, "
          f"d-prime {np.mean(d):.2f}")

    if content is None:
        return
    # Stock-fold check of the content rule (not time-honest: uses other IPOs' December data)
    P, S, n = factorise(c, H, F, Q)
    ipo = np.where((c.status.values == "ipo_2025H2") & (n > 0))[0]
    folds = np.array_split(np.random.default_rng(0).permutation(ipo), 5)
    fold_of = {j: k for k, fold in enumerate(folds) for j in fold}
    for beta in [0, 0.5, 1, 2]:
        C = {}
        for fold in folds:
            Z = {q: H[q].copy() for q in Q}
            for q in Q:
                Z[q][:, fold] = 0
            P2, S2, n2 = factorise(c, Z, F, Q)
            V = stock_vectors(c, S2, n2, content, beta, hidden=fold)
            for j in fold:
                C[j] = unit(P2) @ V[j]
        Y = {j: H[Q[3]][F[Q[3]], j] > 0 for j in ipo}
        js = [j for j in ipo if Y[j].sum() >= 3]
        t1 = np.mean([auc(C[j][F[Q[3]]], Y[j]) for j in js])
        t2 = []
        for a, A in enumerate(js):
            for B in js[a + 1:]:
                if fold_of[A] != fold_of[B]:   # different folds are different spaces
                    continue
                i, k = Y[A] & ~Y[B], Y[B] & ~Y[A]
                if i.any() and k.any():
                    g = (C[A] - C[B])[F[Q[3]]]
                    diff = g[i][:, None] - g[k][None, :]
                    t2.append(((diff > 0) + 0.5 * (diff == 0)).mean())
        print(f"Content CV beta={beta}: Test 1 {t1:.3f}, Test 2 {np.mean(t2):.3f} ({len(js)} listings)")


def main():
    c, m, H, F = load()
    content = load_content(c)
    P, S, n = factorise(c, H, F, Q)
    V = stock_vectors(c, S, n, content)
    cols = [f"d{j}" for j in range(1, K + 1)]
    for name, key, ids, vec in [("stocks.csv", "stock_id", c.stock_id, V),
                                ("managers.csv", "manager_id", m.manager_id, P)]:
        df = pd.DataFrame(vec, columns=cols)
        df.insert(0, key, ids.values)
        df.to_csv(os.path.join(HERE, name), index=False, float_format="%.10f")
    print("Wrote stocks.csv and managers.csv. 2025 listings with holders:",
          int(((c.status == "ipo_2025H2") & (n > 0)).sum()))
    if "--evaluate" in sys.argv:
        evaluate(c, H, F, content)


if __name__ == "__main__":
    main()
