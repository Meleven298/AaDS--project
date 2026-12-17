import numpy as np

from .hashmap import MyHashMap

PRIME = 2147483647 


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class MinHash:

    def __init__(self, num_perm=120, seed=42):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, PRIME, size=num_perm, dtype=np.int64)
        self.b = rng.integers(0, PRIME, size=num_perm, dtype=np.int64)

    def signature(self, items):
        x = np.fromiter((i % PRIME for i in items), dtype=np.int64)
        h = (self.a[:, None] * x[None, :] + self.b[:, None]) % PRIME
        #строка — хеш-функция, столбец — элемент, значение — хеш этого элемента этой функцией
        return h.min(axis=1)

    @staticmethod
    def estimate(sig1, sig2):
        """Доля совпавших позиций ~ коэффициент Жаккара."""
        return float(np.mean(sig1 == sig2))


class LSH:
    def __init__(self, bands, rows):
        self.bands = bands
        self.rows = rows
        self.tables = [MyHashMap() for _ in range(bands)]

    def _key(self, sig, band):
        return tuple(sig[band * self.rows:(band + 1) * self.rows].tolist())

    def insert(self, name, sig):
        for band in range(self.bands):
            key = self._key(sig, band)
            bucket = self.tables[band].get(key)
            if bucket is None:
                self.tables[band].put(key, [name])
            else:
                bucket.append(name)

    def query(self, sig):
        found = set()
        for band in range(self.bands):
            bucket = self.tables[band].get(self._key(sig, band))
            if bucket:
                found.update(bucket)
        return found

    def threshold(self):
        """Примерный порог сходства, где вероятность попасть в кандидаты ~50%."""
        return (1 / self.bands) ** (1 / self.rows)
