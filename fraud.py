import numpy as np
import pandas as pd

from structures.isolation_forest import IsolationForest
from structures.leonardo import smoothsort

FEATURES = {
    "n_log": "log(1 + число оценок)",
    "mean": "средняя оценка",
    "std": "разброс оценок",
    "extreme": "доля крайних оценок (min/max)",
    "same": "доля самой частой оценки",
    "burst": "доля оценок за самый активный день",
    "pop": "средняя популярность оценённых фильмов (log)",
}


def user_features(df, user_col, item_col):
    r = df["rating"]
    lo, hi = r.min(), r.max()
    day = df["created_at"].dt.floor("D")
    pop = np.log1p(df[item_col].map(df[item_col].value_counts()))
    work = pd.DataFrame({"u": df[user_col], "r": r, "ext": (r <= lo) | (r >= hi),
                         "day": day, "pop": pop})
    g = work.groupby("u")
    count = g["r"].size()
    feats = pd.DataFrame({
        "n_log": np.log1p(count),
        "mean": g["r"].mean(),
        "std": g["r"].std().fillna(0),
        "extreme": g["ext"].mean(),
        "same": g["r"].agg(lambda s: s.value_counts().iloc[0]) / count,
        "burst": work.groupby(["u", "day"]).size().groupby("u").max() / count,
        "pop": g["pop"].mean(),
    })
    return feats[list(FEATURES)]


class FraudDetector:
    """Считает оценки аномальности для всех пользователей и помечает долю `contamination`."""

    def __init__(self, df, user_col, item_col, contamination=0.03):
        self.user_col, self.item_col = user_col, item_col
        self.contamination = contamination
        self.features = user_features(df, user_col, item_col)

        X = self.features.values
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
        self.scores = IsolationForest(n_trees=150, sample_size=256, seed=7).fit(X).score(X)
        users = self.features.index.tolist()
        rows = [{"user": u, "score": float(s)} for u, s in zip(users, self.scores)]

        self.ranking = smoothsort(rows, key=lambda x: x["score"], reverse=True)
        k = max(1, round(contamination * len(rows)))
        self.suspects = {x["user"] for x in self.ranking[:k]}
        self.threshold = self.ranking[k - 1]["score"]

    def top(self, n=20):
        out = []
        for x in self.ranking[:n]:
            f = self.features.loc[x["user"]]
            out.append({"user": x["user"], "score": x["score"],
                        "flagged": x["user"] in self.suspects,
                        "feats": [float(f[c]) for c in FEATURES]})
        return out

    def inflated_items(self, df, top=10, min_suspect_ratings=3):
        """Фильмы, у которых средняя оценка сильнее всего меняется после удаления подозрительных."""
        is_s = df[self.user_col].isin(self.suspects)
        all_g = df.groupby(self.item_col)["rating"].agg(["mean", "count"])
        clean = df[~is_s].groupby(self.item_col)["rating"].agg(["mean", "count"])
        sus = df[is_s].groupby(self.item_col)["rating"].size().rename("n_sus")
        t = all_g.join(clean, rsuffix="_clean").join(sus).fillna({"n_sus": 0})
        t = t[(t["n_sus"] >= min_suspect_ratings) & (t["count_clean"] >= 1)]
        t["delta"] = t["mean"] - t["mean_clean"]
        rows = [{"item": i, "n": int(r["count"]), "n_sus": int(r["n_sus"]),
                 "mean": float(r["mean"]), "clean": float(r["mean_clean"]),
                 "delta": float(r["delta"])} for i, r in t.iterrows()]
        return smoothsort(rows, key=lambda x: abs(x["delta"]), reverse=True)[:top]


class Recommender:
    """Рекомендации по похожим пользователям (MinHash + LSH), боты исключаются."""

    def __init__(self, df, user_col, item_col, user_sets):
        self.user_sets = user_sets
        self.ratings = {(u, i): r for u, i, r in
                        zip(df[user_col], df[item_col], df["rating"])}

    def recommend(self, user, neighbours, top=10, min_support=2):
        """neighbours: список (сходство, user_id). Возвращает фильмы, которых пользователь не видел."""
        seen = self.user_sets[user]
        agg = {}
        for sim, v in neighbours:
            for item in self.user_sets[v] - seen:
                r = self.ratings[(v, item)]
                a = agg.setdefault(item, [0.0, 0.0, 0])
                a[0] += sim * r
                a[1] += sim
                a[2] += 1
        rows = [{"item": i, "score": a[0] / a[1], "support": a[2]}
                for i, a in agg.items() if a[2] >= min_support and a[1] > 0]
        return smoothsort(rows, key=lambda x: (x["score"], x["support"]), reverse=True)[:top]
