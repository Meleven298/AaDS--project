def leonardo_numbers(limit):
    nums = [1, 1]
    while nums[-1] < limit:
        nums.append(nums[-1] + nums[-2] + 1)
    return nums


class SmoothSort:
    def __init__(self, key=None):
        self.key = key or (lambda x: x)
        self.comparisons = 0
        self.L = leonardo_numbers(1 << 40)

    def _gt(self, a, i, j):
        """a[i] > a[j] по ключу (с подсчётом сравнений)."""
        self.comparisons += 1
        return self.key(a[i]) > self.key(a[j])

    def _sift(self, a, root, order):
        """Просеять корень дерева порядка order вниз (обычный sift-down по куче Леонардо)."""
        L = self.L
        while order >= 2:
            right = root - 1
            left = root - 1 - L[order - 2]
            if self._gt(a, left, right):
                child, child_order = left, order - 1
            else:
                child, child_order = right, order - 2
            if not self._gt(a, child, root):
                return
            a[root], a[child] = a[child], a[root]
            root, order = child, child_order

    def _trinkle(self, a, root, orders, pos):
        """Поставить корень на своё место среди корней деревьев и просеять внутри дерева.
        orders[pos] - порядок дерева с корнем root."""
        L = self.L
        while pos > 0:
            order = orders[pos]
            prev = root - L[order]
            if not self._gt(a, prev, root):
                break
            if order >= 2:
                if not (self._gt(a, prev, root - 1)
                        and self._gt(a, prev, root - 1 - L[order - 2])):
                    break
            a[prev], a[root] = a[root], a[prev]
            root = prev
            pos -= 1
        self._sift(a, root, orders[pos])

    def sort(self, a):
        n = len(a)
        if n < 2:
            return a
        orders = []
        for i in range(n):
            if len(orders) >= 2 and orders[-2] == orders[-1] + 1:
                last = orders.pop()
                orders[-1] = last + 2
            elif orders and orders[-1] == 1:
                orders.append(0)
            else:
                orders.append(1)
            self._trinkle(a, i, orders, len(orders) - 1)
        L = self.L
        for i in range(n - 1, 0, -1):
            order = orders.pop()
            if order >= 2:
                left = i - 1 - L[order - 2]
                right = i - 1
                orders.append(order - 1)
                self._trinkle(a, left, orders, len(orders) - 1)
                orders.append(order - 2)
                self._trinkle(a, right, orders, len(orders) - 1)
        return a


def smoothsort(values, key=None, reverse=False):
    """Возвращает новый отсортированный список (исходный не меняется)."""
    a = list(values)
    if reverse:
        base = key or (lambda x: x)
        SmoothSort(key=lambda x: _Rev(base(x))).sort(a)
    else:
        SmoothSort(key=key).sort(a)
    return a


class _Rev:
    """Обёртка, переворачивающая порядок сравнения (для reverse=True)."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __gt__(self, other):
        return self.v < other.v
