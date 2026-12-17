import random
import secrets
from time import perf_counter

import csv
import pandas as pd
from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import db
from fraud import FEATURES, FraudDetector, Recommender
from structures.binary_search import binary_search, index_range
from structures.bootstrap import bootstrap_ci, histogram
from structures.hashmap import build_hash_index, linear_search
from structures.leonardo import SmoothSort, leonardo_numbers
from structures.minhash import LSH, MinHash, jaccard
from structures.segment_tree import SegmentTree

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")
db.init()


rows = []
with open("data/data_reviews.csv", "r", encoding="utf-8", newline="") as f:
  reader = csv.reader(f)
  header = next(reader)
  expected_cols = len(header)

  for row in reader:
    if not row:
      continue

    if len(row) == 1 and "," in row[0]:
      row = next(csv.reader([row[0]]))

    if len(row) == expected_cols:
      rows.append(row)

df = pd.DataFrame(rows, columns=header)

df["rating_id"] = pd.to_numeric(df["rating_id"], errors="coerce")
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")

df = df.dropna(subset=["rating_id", "rating", "created_at"]).reset_index(
    drop=True
)
df["rating_id"] = df["rating_id"].astype(int)


keys = df["rating_id"].tolist()
hash_index = build_hash_index(keys)

sort_order = sorted(range(len(keys)), key=keys.__getitem__)
sorted_keys = [keys[i] for i in sort_order]


df_by_time = df.sort_values("created_at").reset_index(drop=True)
tree = SegmentTree(df_by_time["rating"].tolist())
times = df_by_time["created_at"].tolist()
templates.env.globals.update(t_min=times[0].date(), t_max=times[-1].date())


USER_COL = "user_id"
ITEM_COL = "movie_id"

df[USER_COL] = df[USER_COL].astype(float).astype(int)
df[ITEM_COL] = df[ITEM_COL].astype(float).astype(int)

user_sets = {u: set(g) for u, g in df.groupby(USER_COL)[ITEM_COL]}
recommender = Recommender(df, USER_COL, ITEM_COL, user_sets)


minhash = MinHash(num_perm=120)
signatures = {}
lsh_cache = {}
LSH_CONFIGS = {"10x12": (10, 12), "20x6": (20, 6), "30x4": (30, 4), "40x3": (40, 3),
               "60x2": (60, 2)}


def get_signatures():
    if not signatures:
        for user, items in user_sets.items():
            signatures[user] = minhash.signature(items)
    return signatures


def get_lsh(cfg):
    if cfg not in lsh_cache:
        bands, rows = LSH_CONFIGS[cfg]
        index = LSH(bands, rows)
        for user, sig in get_signatures().items():
            index.insert(user, sig)
        lsh_cache[cfg] = index
    return lsh_cache[cfg]



def render(request: Request, name: str, page: str, **context):
    """Рендерит шаблон и выдаёт CSRF-токен (cookie + скрытое поле в формах)."""
    token = request.cookies.get("csrf") or secrets.token_hex(16)
    context.update(page=page, csrf=token)
    response = templates.TemplateResponse(request=request, name=name, context=context)
    if "csrf" not in request.cookies:
        response.set_cookie("csrf", token, httponly=True, samesite="strict")
    return response


def check_csrf(request: Request, form_token: str):
    return
    cookie = request.cookies.get("csrf", "")
    if not cookie or not secrets.compare_digest(cookie, form_token):
        raise HTTPException(status_code=403, detail="Неверный CSRF-токен")



@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return render(request, "index.html", "index",
                  n=len(df), mean=df["rating"].mean(),
                  has_users=bool(user_sets), n_users=len(user_sets))


@app.get("/stats", response_class=HTMLResponse)
def stats(request: Request):
    ratings = pd.Series(tree.a)
    dist = ratings.value_counts().sort_index()
    by_year = ratings.groupby(df_by_time["created_at"].dt.year).agg(["count", "mean"])

    top_items = top_users = None
    if ITEM_COL:
        top_items = df[ITEM_COL].value_counts().head(10)
    if USER_COL:
        top_users = df[USER_COL].value_counts().head(10)

    return render(
        request, "stats.html", "stats",
        n=len(ratings), mean=ratings.mean(), median=ratings.median(),
        std=ratings.std(), dist=list(dist.items()), max_dist=int(dist.max()),
        years=[(int(y), int(r["count"]), float(r["mean"])) for y, r in by_year.iterrows()],
        top_items=None if top_items is None else list(top_items.items()),
        top_users=None if top_users is None else list(top_users.items()),
        item_col=ITEM_COL, user_col=USER_COL,
    )


@app.get("/search", response_class=HTMLResponse)
def search(request: Request, rating_id: int | None = None):
    row = None
    hash_ms = linear_ms = bin_ms = 0

    if rating_id is not None:
        start = perf_counter()
        row_id = hash_index.get(rating_id)
        hash_ms = (perf_counter() - start) * 1000

        start = perf_counter()
        linear_search(keys, rating_id)
        linear_ms = (perf_counter() - start) * 1000

        start = perf_counter()
        pos = binary_search(sorted_keys, rating_id)
        bin_ms = (perf_counter() - start) * 1000
        assert (pos is None) == (row_id is None) 

        if row_id is not None:
            row = df.iloc[row_id].to_dict()
        db.log("search", f"rating_id={rating_id}, найдено={row is not None}, "
                         f"хеш={hash_ms:.4f} мс, бинарный={bin_ms:.4f} мс, "
                         f"линейный={linear_ms:.4f} мс")

    return render(request, "search.html", "search", rating_id=rating_id, row=row,
                  hash_ms=hash_ms, linear_ms=linear_ms, bin_ms=bin_ms)


@app.get("/segment", response_class=HTMLResponse)
def segment(request: Request, l: int | None = None, r: int | None = None):
    result = error = None

    if l is not None and r is not None:
        try:
            result = tree.query(l, r)
            db.log("segment", f"сумма на [{l}, {r}] = {result}")
        except IndexError as e:
            error = str(e)

    return render(request, "segment.html", "segment", n=tree.n, l=l, r=r,
                  result=result, error=error, message=None, period=None,
                  date_from="", date_to="")


@app.get("/period", response_class=HTMLResponse)
def period(request: Request, date_from: str = "", date_to: str = ""):
    """Средняя оценка за период: бинарный поиск переводит даты в индексы, дерево считает сумму."""
    result = error = None
    try:
        lo = pd.Timestamp(date_from)
        hi = pd.Timestamp(date_to) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        found = index_range(times, lo, hi)
        if found is None:
            error = "За этот период оценок нет"
        else:
            l, r = found
            total = tree.query(l, r)
            result = {"l": l, "r": r, "count": r - l + 1, "sum": total,
                      "mean": total / (r - l + 1)}
            db.log("period", f"{date_from} — {date_to}: оценок={result['count']}, "
                             f"средняя={result['mean']:.3f}")
    except (ValueError, TypeError):
        error = "Укажите обе даты в формате ГГГГ-ММ-ДД"
    return render(request, "segment.html", "segment", n=tree.n, l=None, r=None,
                  result=None, error=error, message=None, period=result,
                  date_from=date_from, date_to=date_to)


@app.post("/segment/update", response_class=HTMLResponse)
def segment_update(request: Request, i: int = Form(), x: float = Form(),
                   csrf: str = Form("")):
    check_csrf(request, csrf)
    error = message = None

    if not 0.5 <= x <= 5:
        error = "Оценка должна быть от 0.5 до 5"
    else:
        try:
            old = tree.a[i] if 0 <= i < tree.n else None
            tree.update(i, x)
            message = f"Оценка №{i}: {old} → {x}"
            db.log("update", message)
        except IndexError as e:
            error = str(e)

    return render(request, "segment.html", "segment", n=tree.n, l=None, r=None,
                  result=None, error=error, message=message, period=None,
                  date_from="", date_to="")


@app.get("/bootstrap", response_class=HTMLResponse)
def bootstrap_page(
    request: Request,
    run: int = 0,
    l: int | None = None,
    r: int | None = None,
    stat: str = Query("mean", pattern="^(mean|median)$"),
    n_boot: int = Query(1000, ge=100, le=5000),
    confidence: float = Query(0.95, ge=0.5, le=0.999),
):
    """Бутстрэп-интервал для оценок. Берёт данные из дерева отрезков (с учётом правок)."""
    res = error = bins = None
    lo = 0 if l is None else l
    hi = tree.n - 1 if r is None else r

    if run:
        if not (0 <= lo <= hi < tree.n):
            error = f"Некорректный диапазон [{lo}, {hi}] для длины {tree.n}"
        else:
            try:
                res = bootstrap_ci(tree.a[lo:hi + 1], n_boot=n_boot,
                                   confidence=confidence, stat=stat)
                bins = histogram(res["estimates"])
                db.log("bootstrap",
                       f"{stat} на [{lo}, {hi}], B={n_boot}, доверие={confidence}: "
                       f"{res['stat']:.3f} [{res['low']:.3f}; {res['high']:.3f}]")
            except ValueError as e:
                error = str(e)

    return render(request, "bootstrap.html", "bootstrap", n=tree.n, l=lo, r=hi,
                  stat=stat, n_boot=n_boot, confidence=confidence,
                  res=res, bins=bins, error=error)


@app.get("/similar", response_class=HTMLResponse)
def similar(
    request: Request,
    user_id: int | None = None,
    cfg: str = Query("20x6", pattern="^(10x12|20x6|30x4|40x3|60x2)$"),
    top: int = Query(10, ge=1, le=50),
):

    ctx = dict(user_id=user_id, cfg=cfg, top=top, configs=list(LSH_CONFIGS),
               has_data=bool(user_sets), error=None, found=None)
    if not user_sets:
        return render(request, "similar.html", "similar", **ctx)

    biggest = sorted(user_sets, key=lambda u: -len(user_sets[u]))[:8]
    ctx["examples"] = biggest
    ctx["n_users"] = len(user_sets)

    if user_id is not None:
        if user_id not in user_sets:
            ctx["error"] = f"Пользователя {user_id} в данных нет"
        else:
            sigs = get_signatures()
            index = get_lsh(cfg)
            mine = user_sets[user_id]

            start = perf_counter()
            cands = index.query(sigs[user_id]) - {user_id}
            scored = sorted(
                ((MinHash.estimate(sigs[user_id], sigs[c]), c) for c in cands),
                reverse=True)[:top]
            lsh_ms = (perf_counter() - start) * 1000

            start = perf_counter()
            exact = sorted(
                ((jaccard(mine, s), u) for u, s in user_sets.items() if u != user_id),
                reverse=True)
            brute_ms = (perf_counter() - start) * 1000

            true_top = {u for j, u in exact[:top] if j > 0}
            lsh_top = {c for _, c in scored}
            recall = len(true_top & lsh_top) / len(true_top) if true_top else None

            ctx["found"] = {
                "n_items": len(mine),
                "rows": [{"user": c, "est": e, "exact": jaccard(mine, user_sets[c]),
                          "n_items": len(user_sets[c])} for e, c in scored],
                "n_cands": len(cands), "total": len(user_sets) - 1,
                "lsh_ms": lsh_ms, "brute_ms": brute_ms, "recall": recall,
                "threshold": index.threshold(),
                "best_exact": exact[:top],
            }
           

    return render(request, "similar.html", "similar", **ctx)




detectors = {}
CONTAMINATION = {"0.01": "1%", "0.03": "3%", "0.05": "5%", "0.10": "10%"}


def get_detector(contamination="0.03"):
    if contamination not in detectors:
        detectors[contamination] = FraudDetector(df, USER_COL, ITEM_COL, float(contamination))
    return detectors[contamination]



@app.get("/anomalies", response_class=HTMLResponse)
def anomalies(
    request: Request,
    contamination: str = Query("0.03", pattern="^(0.01|0.03|0.05|0.10)$"),
    movie_id: int | None = None,
):
    ctx = dict(has_data=bool(user_sets), contamination=contamination,
               options=CONTAMINATION, features=FEATURES, movie_id=movie_id,
               error=None, cmp=None)
    if not user_sets:
        return render(request, "anomalies.html", "anomalies", **ctx)

    start = perf_counter()
    det = get_detector(contamination)
    ctx.update(det=det, top=det.top(25), items=det.inflated_items(df),
               n_users=len(det.features), n_sus=len(det.suspects),
               fit_ms=(perf_counter() - start) * 1000)

    if movie_id is not None:
        part = df[df[ITEM_COL] == movie_id]
        clean = part[~part[USER_COL].isin(det.suspects)]
        try:
            if part.empty:
                raise ValueError(f"Фильма {movie_id} в данных нет")
            a = bootstrap_ci(part["rating"].tolist(), n_boot=1000, seed=1)
            b = bootstrap_ci(clean["rating"].tolist(), n_boot=1000, seed=1)
            ctx["cmp"] = {"all": a, "clean": b, "removed": len(part) - len(clean)}
            db.log("anomalies", f"фильм {movie_id}: {a['stat']:.2f} → {b['stat']:.2f} "
                                f"после удаления {len(part) - len(clean)} подозрительных оценок")
        except ValueError as e:
            ctx["error"] = str(e)
    else:
        db.log("anomalies", f"подозрительных {len(det.suspects)} из {len(det.features)} "
                            f"(доля {CONTAMINATION[contamination]})")
    return render(request, "anomalies.html", "anomalies", **ctx)


@app.get("/recommend", response_class=HTMLResponse)
def recommend(request: Request, user_id: int | None = None,
              top: int = Query(10, ge=1, le=30)):
    """Рекомендации по похожим пользователям (LSH). Сравниваем: с ботами и без них."""
    ctx = dict(has_data=bool(user_sets), user_id=user_id, top=top, error=None, res=None)
    if not user_sets:
        return render(request, "recommend.html", "recommend", **ctx)

    det = get_detector()
    ctx["examples"] = [u for u in sorted(user_sets, key=lambda u: -len(user_sets[u]))
                       if u not in det.suspects][:6]
    ctx["bots"] = [x["user"] for x in det.top(3)]

    if user_id is not None:
        if user_id not in user_sets:
            ctx["error"] = f"Пользователя {user_id} в данных нет"
        else:
            sigs = get_signatures()
            cands = get_lsh("60x2").query(sigs[user_id]) - {user_id}

            def neighbours(pool):
                scored = sorted(((MinHash.estimate(sigs[user_id], sigs[c]), c)
                                 for c in pool), reverse=True)[:30]
                return [(s, c) for s, c in scored if s > 0]

            raw_n = neighbours(cands)
            clean_n = neighbours(cands - det.suspects)
            raw = recommender.recommend(user_id, raw_n, top)
            clean = recommender.recommend(user_id, clean_n, top)
            clean_ids = {x["item"] for x in clean}
            for x in raw:
                x["fake"] = x["item"] not in clean_ids
            ctx["res"] = {
                "n_cands": len(cands), "n_bots_in_cands": len(cands & det.suspects),
                "raw": raw, "clean": clean, "n_fake": sum(x["fake"] for x in raw),
                "n_items": len(user_sets[user_id]),
            }
            db.log("recommend", f"user={user_id}: кандидатов={len(cands)}, ботов среди них="
                                f"{len(cands & det.suspects)}, накрученных в выдаче="
                                f"{ctx['res']['n_fake']}")
    return render(request, "recommend.html", "recommend", **ctx)


@app.get("/sort", response_class=HTMLResponse)
def sort_page(request: Request, n: int = Query(5000, ge=100, le=20000)):
    """Плавная сортировка на деревьях Леонардо: число сравнений на разных входах."""
    rnd = random.Random(1)
    base = list(range(n))
    nearly = base[:]
    for _ in range(max(1, n // 100)):
        i, j = rnd.randrange(n), rnd.randrange(n)
        nearly[i], nearly[j] = nearly[j], nearly[i]
    shuffled = base[:]
    rnd.shuffle(shuffled)
    inputs = [("уже отсортирован", base), ("почти отсортирован (1% перестановок)", nearly),
              ("случайный", shuffled), ("в обратном порядке", base[::-1])]

    rows = []
    for name, data in inputs:
        arr = list(data)
        s = SmoothSort()
        start = perf_counter()
        s.sort(arr)
        ms = (perf_counter() - start) * 1000
        rows.append({"name": name, "cmp": s.comparisons, "ms": ms, "ok": arr == sorted(data)})
    db.log("sort", f"n={n}, сравнений: " + ", ".join(str(r["cmp"]) for r in rows))
    return render(request, "sort.html", "sort", n=n, rows=rows,
                  nlogn=int(n * n.bit_length()), leo=leonardo_numbers(10 ** 5)[:14])


@app.get("/data", response_class=HTMLResponse)
def data_view(
    request: Request,
    page: int = Query(1, ge=1),
    sort: str = "rating_id",
    order: str = Query("asc", pattern="^(asc|desc)$"),
):
    per_page = 25
    if sort not in df.columns:
        sort = "rating_id"
    ordered = df.sort_values(sort, ascending=(order == "asc"))
    pages = max(1, -(-len(ordered) // per_page))
    page = min(page, pages)
    chunk = ordered.iloc[(page - 1) * per_page: page * per_page]

    return render(request, "data.html", "data",
                  columns=list(df.columns), rows=chunk.values.tolist(),
                  page_no=page, pages=pages, sort=sort, order=order, total=len(df))


@app.get("/history", response_class=HTMLResponse)
def history(request: Request, kind: str = Query("", pattern="^(|search|segment|period|update|bootstrap|similar|anomalies|recommend|sort)$")):
    return render(request, "history.html", "history",
                  rows=db.recent(kind or None), kind=kind, counts=db.counts())


@app.post("/history/clear")
def history_clear(request: Request, csrf: str = Form("")):
    check_csrf(request, csrf)
    db.clear()
    return RedirectResponse("/history", status_code=303)
