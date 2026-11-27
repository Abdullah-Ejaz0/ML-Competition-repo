"""Recommender systems: "what should this user see next?" (products, movies, courses, songs...).

Interactions CSV: user, item, [rating], [timestamp].
  python dl/recommender.py train --csv data/ratings.csv --user user_id --item item_id [--rating rating] [--time ts]
  python dl/recommender.py recommend --user_id 42 --k 10
  python dl/recommender.py train --csv ... --task rating      # predict star ratings (RMSE) instead of top-K lists

Ranking task (default) — models compared on a per-user holdout (each user's LAST interaction(s) if --time is
given, else a random 20%), never seen in training:
  popularity      most-interacted items (the baseline every recommender must beat)
  item_knn        item-item cosine similarity on the user x item matrix (classic collaborative filtering)
  svd             truncated SVD latent factors of the user x item matrix (matrix factorisation)
Metrics: Precision@K, Recall@K, NDCG@K, HitRate@K, catalogue coverage. Best by NDCG@K is saved.
Rating task: global/user/item-bias baseline vs. biased matrix factorisation (SGD, early-stopped on validation RMSE).
Cold-start users get the popularity list.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)


def load(a):
    df = pd.read_csv(a.csv)
    df = df.dropna(subset=[a.user, a.item])
    df[a.user], df[a.item] = df[a.user].astype(str), df[a.item].astype(str)
    if a.rating and a.rating in df:
        df[a.rating] = pd.to_numeric(df[a.rating], errors="coerce")
        df = df.dropna(subset=[a.rating])
    return df


def split(df, a, frac=0.2, seed=42):
    """Per-user holdout: last interaction(s) by time if available, else random. Users with 1 interaction stay in train."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for _, g in df.groupby(a.user):
        if len(g) < 2:
            continue
        n = max(1, int(round(len(g) * frac)))
        idx = g.sort_values(a.time).index[-n:] if a.time and a.time in g else rng.choice(g.index, n, replace=False)
        test_idx.extend(idx)
    te = df.loc[test_idx]
    return df.drop(index=test_idx), te


class Index:
    def __init__(self, df, a):
        self.users = {u: i for i, u in enumerate(sorted(df[a.user].unique()))}
        self.items = {it: i for i, it in enumerate(sorted(df[a.item].unique()))}
        self.item_names = np.array(sorted(df[a.item].unique()))

    def matrix(self, df, a, implicit=True):
        r = df[a.user].map(self.users).to_numpy()
        c = df[a.item].map(self.items).to_numpy()
        v = np.ones(len(df)) if implicit or not a.rating else df[a.rating].to_numpy(float)
        return sparse.csr_matrix((v, (r, c)), shape=(len(self.users), len(self.items)))


# ------------------------------------------------------------------ ranking models -> score matrix rows
class Popularity:
    def fit(self, R):
        self.pop = np.asarray(R.sum(0)).ravel()
        return self

    def scores(self, R, users):
        return np.tile(self.pop, (len(users), 1)).astype(float)


class ItemKNN:
    def __init__(self, k=100):
        self.k = k

    def fit(self, R):
        from sklearn.preprocessing import normalize
        X = normalize(R.T.tocsr().astype(float))  # items x users, L2 rows
        S = (X @ X.T).tocsr()
        S.setdiag(0)
        S.eliminate_zeros()
        if S.shape[0] > self.k:  # keep top-k neighbours per item (denoise + speed)
            S = S.tolil()
            for i in range(S.shape[0]):
                row = np.asarray(S.data[i])
                if len(row) > self.k:
                    keep = np.argsort(row)[-self.k:]
                    S.rows[i] = [S.rows[i][j] for j in keep]
                    S.data[i] = [S.data[i][j] for j in keep]
            S = S.tocsr()
        self.S = S
        return self

    def scores(self, R, users):
        return np.asarray((R[users] @ self.S).todense(), dtype=float)


class SVDRec:
    def __init__(self, k=64):
        self.k = k

    def fit(self, R):
        from sklearn.decomposition import TruncatedSVD
        k = max(2, min(self.k, min(R.shape) - 1))
        self.svd = TruncatedSVD(k, random_state=42).fit(R.astype(float))
        return self

    def scores(self, R, users):
        U = self.svd.transform(R[users].astype(float))
        return U @ self.svd.components_


def rank_metrics(model, R_train, test, idx, a, k):
    users = sorted(set(test[a.user].map(idx.users).dropna().astype(int)))
    truth = test.assign(u=test[a.user].map(idx.users), i=test[a.item].map(idx.items)).dropna(subset=["u", "i"])
    truth = truth.groupby("u")["i"].apply(lambda s: set(s.astype(int)))
    P = R_ = N = H = 0.0
    shown = set()
    for b in range(0, len(users), 1024):
        batch = users[b:b + 1024]
        S = model.scores(R_train, batch)
        seen = R_train[batch]
        S[seen.nonzero()] = -np.inf  # never recommend what the user already has
        top = np.argpartition(-S, min(k, S.shape[1] - 1), axis=1)[:, :k]
        for row, u in enumerate(batch):
            rec = top[row][np.argsort(-S[row, top[row]])]
            rel = truth.get(u, set())
            hits = [1 if i in rel else 0 for i in rec]
            shown.update(rec.tolist())
            P += sum(hits) / k
            R_ += sum(hits) / max(1, len(rel))
            H += 1 if sum(hits) else 0
            dcg = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
            idcg = sum(1 / np.log2(r + 2) for r in range(min(len(rel), k)))
            N += dcg / idcg if idcg else 0
    n = max(1, len(users))
    return {f"precision@{k}": P / n, f"recall@{k}": R_ / n, f"ndcg@{k}": N / n, f"hitrate@{k}": H / n,
            "coverage": len(shown) / R_train.shape[1], "users_evaluated": n}


# ------------------------------------------------------------------ rating task
def biased_mf(tr, va, a, idx, factors=32, epochs=40, lr=0.01, reg=0.05, budget_s=600):
    rng = np.random.default_rng(42)
    u = tr[a.user].map(idx.users).to_numpy()
    i = tr[a.item].map(idx.items).to_numpy()
    r = tr[a.rating].to_numpy(float)
    mu = r.mean()
    bu, bi = np.zeros(len(idx.users)), np.zeros(len(idx.items))
    Pu, Qi = rng.normal(0, 0.05, (len(idx.users), factors)), rng.normal(0, 0.05, (len(idx.items), factors))
    vu, vi = va[a.user].map(idx.users), va[a.item].map(idx.items)
    ok = vu.notna() & vi.notna()
    vu, vi, vr = vu[ok].astype(int).to_numpy(), vi[ok].astype(int).to_numpy(), va.loc[ok, a.rating].to_numpy(float)
    best, best_state, bad, t0 = np.inf, None, 0, time.time()
    for ep in range(epochs):
        for j in rng.permutation(len(r)):
            uu, ii = u[j], i[j]
            e = r[j] - (mu + bu[uu] + bi[ii] + Pu[uu] @ Qi[ii])
            bu[uu] += lr * (e - reg * bu[uu])
            bi[ii] += lr * (e - reg * bi[ii])
            pu = Pu[uu].copy()
            Pu[uu] += lr * (e * Qi[ii] - reg * Pu[uu])
            Qi[ii] += lr * (e * pu - reg * Qi[ii])
        pred = np.clip(mu + bu[vu] + bi[vi] + (Pu[vu] * Qi[vi]).sum(1), r.min(), r.max())
        rmse = float(np.sqrt(((pred - vr) ** 2).mean()))
        if rmse < best - 1e-4:
            best, best_state, bad = rmse, (mu, bu.copy(), bi.copy(), Pu.copy(), Qi.copy()), 0
        else:
            bad += 1
            if bad >= 3:
                break
        if time.time() - t0 > budget_s:
            print("TIME BUDGET: stopping MF early")
            break
    return best, best_state


def train(a):
    t0 = time.time()
    df = load(a)
    tr, te = split(df, a)
    idx = Index(df, a)
    print(f"{len(idx.users)} users | {len(idx.items)} items | {len(df)} interactions | test {len(te)}")
    if a.task == "rating":
        if not a.rating:
            raise SystemExit("--task rating needs --rating")
        mu = tr[a.rating].mean()
        bu = tr.groupby(a.user)[a.rating].mean() - mu
        bi = tr.groupby(a.item)[a.rating].mean() - mu
        base = (mu + te[a.user].map(bu).fillna(0) + te[a.item].map(bi).fillna(0)).clip(df[a.rating].min(), df[a.rating].max())
        base_rmse = float(np.sqrt(((base - te[a.rating]) ** 2).mean()))
        mf_rmse, state = biased_mf(tr, te, a, idx, budget_s=a.time_budget_min * 60)
        print(f"RMSE  bias baseline={base_rmse:.4f} | biased MF={mf_rmse:.4f}")
        joblib.dump({"task": "rating", "idx": idx, "state": state, "args": vars(a)}, ART / "recommender.joblib")
        m = {"task": "rating", "rmse_baseline": base_rmse, "rmse_mf": mf_rmse}
    else:
        R = idx.matrix(tr, a, implicit=True)
        board, models = {}, {}
        for name, mdl in (("popularity", Popularity()), ("item_knn", ItemKNN(a.knn_k)), ("svd", SVDRec(a.factors))):
            tm = time.time()
            models[name] = mdl.fit(R)
            board[name] = rank_metrics(mdl, R, te, idx, a, a.k)
            print(f"  {name:<11} " + " ".join(f"{k}={v:.4f}" for k, v in board[name].items() if k != "users_evaluated")
                  + f" | {time.time() - tm:.1f}s")
        best = max(board, key=lambda n: board[n][f"ndcg@{a.k}"])
        Rall = idx.matrix(df, a, implicit=True)
        final = {"popularity": Popularity, "item_knn": lambda: ItemKNN(a.knn_k), "svd": lambda: SVDRec(a.factors)}[best]().fit(Rall)
        joblib.dump({"task": "rank", "best": best, "model": final, "pop": Popularity().fit(Rall), "R": Rall,
                     "idx": idx, "args": vars(a)}, ART / "recommender.joblib")
        m = {"task": "rank", "k": a.k, "best": best, "metrics": board}
        print(f"SELECTED {best} (NDCG@{a.k})")
    m["train_minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(m, open(ART / "recommender_metrics.json", "w"), indent=2, default=float)


class Recommender:
    def __init__(self):
        if not (ART / "recommender.joblib").exists():
            raise FileNotFoundError("No recommender. Run: python dl/recommender.py train ...")
        self.b = joblib.load(ART / "recommender.joblib")
        self.idx = self.b["idx"]

    def recommend(self, user, k=10) -> list[dict]:
        b, idx = self.b, self.idx
        if b["task"] == "rating":
            mu, bu, bi, Pu, Qi = b["state"]
            if str(user) not in idx.users:
                s = mu + bi
            else:
                u = idx.users[str(user)]
                s = mu + bu[u] + bi + Qi @ Pu[u]
            top = np.argsort(-s)[:k]
            return [{"item": str(idx.item_names[i]), "score": round(float(s[i]), 3)} for i in top]
        if str(user) not in idx.users:  # cold start
            s = b["pop"].scores(b["R"], [0])[0]
            seen = set()
        else:
            u = idx.users[str(user)]
            s = b["model"].scores(b["R"], [u])[0]
            seen = set(b["R"][u].indices)
        s = s.astype(float)
        s[list(seen)] = -np.inf
        top = np.argsort(-s)[:k]
        return [{"item": str(idx.item_names[i]), "score": round(float(s[i]), 4)} for i in top]

    def history(self, user) -> list[str]:
        if str(user) not in self.idx.users:
            return []
        return [str(x) for x in self.idx.item_names[self.b["R"][self.idx.users[str(user)]].indices]] if "R" in self.b else []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "recommend"])
    ap.add_argument("--csv")
    ap.add_argument("--user", default="user_id")
    ap.add_argument("--item", default="item_id")
    ap.add_argument("--rating", default=None)
    ap.add_argument("--time", default=None)
    ap.add_argument("--task", default="rank", choices=["rank", "rating"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--knn_k", type=int, default=100)
    ap.add_argument("--factors", type=int, default=64)
    ap.add_argument("--time_budget_min", type=float, default=10)
    ap.add_argument("--user_id", default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        print(json.dumps(Recommender().recommend(a.user_id, a.k), indent=2))
