def lower_bound(a, x):
    """Первый индекс"""

    lo, hi = 0, len(a)


    while lo < hi:
        mid = (lo + hi) // 2

        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid

    return lo

def upper_bound(a, x):
    """Последний индекс"""

    lo, hi = 0, len(a)

    while lo < hi:
        mid = (lo + hi) // 2

        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid

    return lo

def binary_search(a, x):
    """Индекс элемента x в отсортированном a или None."""

    i = lower_bound(a, x)

    if i < len(a) and a[i] == x:
        return i
    
    return None

def index_range(a, lo, hi):
    """Отрезок индексов [l, r] элементов с lo <= a[i] <= hi или None, если таких нет."""

    l = lower_bound(a, lo)
    r = upper_bound(a, hi) - 1

    if l <= r:
        return (l,r)
    else:
        return None
