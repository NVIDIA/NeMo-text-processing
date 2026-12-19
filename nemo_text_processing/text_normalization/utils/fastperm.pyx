# cython: language_level=3, boundscheck=False, wraparound=False
import itertools
from collections import OrderedDict

PRESERVE_ORDER_KEY = "preserve_order"
# base/graph_utils.py TOKEN_OPEN / TOKEN_CLOSE, repeated so this module imports nothing from the package
TOKEN_OPEN, TOKEN_CLOSE = "\x01", "\x02"


cdef inline bint _keych(Py_UCS4 c):
    return (c >= u"a" and c <= u"z") or (c >= u"A" and c <= u"Z") or c == u"_"


cdef class TokenParser:
    # index scanning over the str, keys by a typed char loop, values by find('" '); same output as TokenParser
    cdef str s
    cdef Py_ssize_t i, n

    def __call__(self, str text):
        self.s = text
        self.n = len(text)
        self.i = 0

    cdef inline void _ws(self):
        while self.i < self.n and self.s[self.i] == u" ":
            self.i += 1

    def parse(self):
        return self._seq()

    cdef list _seq(self):
        cdef list out = []
        cdef Py_ssize_t j
        cdef str key
        while True:
            self._ws()
            if self.i >= self.n:
                break
            j = self.i
            while j < self.n and _keych(self.s[j]):
                j += 1
            if j == self.i:
                break
            key = self.s[self.i : j]
            self.i = j
            self._ws()
            if key == PRESERVE_ORDER_KEY:
                assert self.s[self.i] == u":"
                self.i += 1
                self._ws()
                assert self.s.startswith("true", self.i)
                self.i += 4
                value = True
            else:
                value = self._value()
            d = OrderedDict()
            d[key] = value
            out.append(d)
        return out

    cdef object _value(self):
        cdef Py_UCS4 c = self.s[self.i]
        cdef Py_ssize_t j
        if c == u":":
            self.i += 1
            self._ws()
            assert self.s[self.i] == u'"'
            self.i += 1
            j = self.s.find('" ', self.i)
            if j < 0:
                raise ValueError()
            v = self.s[self.i : j] or None
            self.i = j + 1
            return v
        if c == u"{":
            self.i += 1
            d = OrderedDict()
            for t in self._seq():
                d.update(t)
            assert self.s[self.i] == u"}"
            self.i += 1
            return d
        raise ValueError()


cdef list _orders(list idx, list keys, object trie):
    cdef list out = []
    cdef Py_ssize_t a, n = len(idx)
    if n == 0:
        if trie is None or None in trie:
            out.append(())
        return out
    for a in range(n):
        k = keys[idx[a]]
        if trie is not None and k not in trie:
            continue
        for rest in _orders(idx[:a] + idx[a + 1 :], keys, None if trie is None else trie[k]):
            out.append((idx[a],) + rest)
    return out


cdef list _heads(str k, object v, object tries):
    if isinstance(v, str):
        return [k + ': "' + v + '" ']
    if isinstance(v, OrderedDict):
        if k == "tokens":
            return [TOKEN_OPEN + " " + r + " " + TOKEN_CLOSE + " " for r in _perms(v, tries, k)]
        return [" " + k + " { " + r + " } " for r in _perms(v, tries, k)]
    if isinstance(v, bool):
        return [k + ": true "]
    raise ValueError("Key: " + str(k) + " Value: " + str(v))


cdef list _perms(object d, object tries, object name):
    # each field's serializations are built once and reused across orders, where permute re-serializes per order
    cdef list keys = list(d.keys())
    cdef list heads = [_heads(k, v, tries) for k, v in d.items()]
    cdef list orders, acc, out = []
    if PRESERVE_ORDER_KEY in d:
        orders = [tuple(range(len(keys)))]
    else:
        orders = _orders(list(range(len(keys))), keys, tries.get(name) if tries else None)
    for order in orders:
        acc = [""]
        for j in order:
            acc = [s + h for s in acc for h in <list>heads[j]]
        out.extend(acc)
    return out


def generate_permutations(list tokens, tries=None):
    lists = [[" " + t + " "] if isinstance(t, str) else _perms(t, tries, None) for t in tokens]
    for combo in itertools.product(*lists):
        yield "".join(combo)
