import argparse
import re

import numpy as np
import pandas as pd

OPENERS = [
    ["Худший фильм, что я видел", "Полный провал", "Жалею о потраченном времени",
     "Смотреть это невозможно", "Разочарование года"],
    ["Фильм слабый", "Ожидал большего", "Скучновато", "Вышло не очень",
     "Не зацепило"],
    ["Фильм на один раз", "Неплохо, но без восторга", "Средненько",
     "Есть и плюсы, и минусы", "Смотреть можно"],
    ["Хороший фильм", "Приятно удивил", "Достойная картина", "Мне понравилось",
     "Отличный вечер, спасибо фильму"],
    ["Шедевр!", "Один из любимых фильмов", "Великолепно", "Пересматривал бы снова и снова",
     "Обязательно к просмотру"],
]
CLOSERS = [
    ["Не рекомендую никому.", "Оценка — минимум.", "Лучше посмотреть что-то другое.", "Больше не буду."],
    ["Вряд ли пересмотрю.", "Можно было лучше.", "Только если нечего больше смотреть.", "Рекомендовать не стану."],
    ["Посмотреть стоит, но без завышенных ожиданий.", "Твёрдая середина.", "Вполне подойдёт на вечер.",
     "Рекомендую на любителя."],
    ["Рекомендую!", "Советую друзьям.", "Твёрдая четвёрка.", "Стоит своего времени."],
    ["Рекомендую всем!", "Десять из десяти.", "Смотреть обязательно.", "Теперь это в моей коллекции любимых."],
]
JUDGE = [
    ["Для жанра «{g}» вышло слишком вымученно.", "Как «{g}» — слабо.", "От «{g}» ждал большего."],
    ["Как «{g}» — на любителя.", "Для жанра «{g}» то удачно, то нет.", "К жанру «{g}» есть вопросы, но терпимо."],
    ["Отличный образец жанра «{g}».", "Жанр «{g}» раскрыт на славу.", "Как «{g}» — просто находка."],
]
TITLE_BITS = ["«{t}»: ", "", "", "Про «{t}»: ", ""]
YEAR = re.compile(r"\s*\(\d{4}\)\s*$")


def _bucket(r):
    r = np.asarray(r, dtype=float)
    return np.select([r <= 1.5, r <= 2.5, r <= 3.5, r <= 4.5], [0, 1, 2, 3], default=4)


def make_reviews(ratings, titles, genres, seed=42):
    rng = np.random.default_rng(seed)
    n = len(ratings)
    b = _bucket(ratings)
    o, c, j, t = (rng.integers(0, 5, n), rng.integers(0, 4, n),
                  rng.integers(0, 3, n), rng.integers(0, len(TITLE_BITS), n))
    use_genre = rng.random(n) < 0.7
    out = []
    for i in range(n):
        bi = b[i]
        op = OPENERS[bi][o[i]]
        parts = [op if op.endswith("!") else op + "."]
        if use_genre[i] and genres[i] not in ("", "nan", "(no genres listed)"):
            tone = 0 if bi <= 1 else (1 if bi == 2 else 2)
            parts.append(JUDGE[tone][j[i]].format(g=genres[i]))
        parts.append(CLOSERS[bi][c[i]])
        text = " ".join(parts)
        prefix = TITLE_BITS[t[i]].format(t=YEAR.sub("", titles[i])) if titles[i] else ""
        out.append(prefix + text[0].lower() + text[1:] if prefix else text)
    return out


def add_reviews(df, share=0.6, seed=42, column="review"):
    df = df.copy()
    genre = df["main_genre"] if "main_genre" in df else df["genres"].str.split("|").str[0]
    clean = lambda col: np.array([x if isinstance(x, str) else "" for x in col], dtype=object)
    ratings = pd.to_numeric(df["rating"], errors="coerce").fillna(3.0).to_numpy()
    reviews = pd.Series(
        make_reviews(ratings, clean(df["title"]), clean(genre), seed),
        index=df.index, dtype="object")
    has = np.random.default_rng(seed + 1).random(len(df)) < share
    df[column] = reviews.where(has)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--share", type=float, default=0.6, help="доля оценок с отзывом (0..1)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    data = pd.read_csv(a.src, parse_dates=["created_at"])
    data = add_reviews(data, a.share, a.seed)
    data.to_csv(a.dst, index=False)
    print(f"{len(data)} строк, колонки: {list(data.columns)}; отзывов: {data['review'].notna().sum()}")
    