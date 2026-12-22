"""Identity memoisation of evaluate_v5's walk-index mappings (pure functions of the evaluation walks, identical for every
checkpoint of a problem). Keyed by object identity of both arguments; the arguments are kept alive in the cache, so an id
cannot be reused by another object while its entry exists. Non-array inputs (fresh objects each call) simply miss.
Results are returned as read-only views so a caller cannot mutate a cached value."""
import threading
import numpy as np

_C = {}; _L = threading.Lock(); _S = dict(hit=0, miss=0); MAX = 20000


def _wrap(fn, kw):
    def g(*args, **kwargs):
        a = args + tuple(kwargs[k] for k in kw if k in kwargs)
        if len(a) != 2 or not all(isinstance(x, np.ndarray) for x in a):
            return fn(*args, **kwargs)
        small = a[0].size <= 4096                                       # small references: exact content key (np.eye(4) is rebuilt per call)
        rk = (a[0].dtype.str, a[0].shape, a[0].tobytes()) if small else id(a[0])
        key = (fn.__name__, rk, id(a[1]))
        with _L:
            hit = _C.get(key)
        if hit is not None and (small or hit[0] is a[0]) and hit[1] is a[1]:
            _S["hit"] += 1; return hit[2]
        out = fn(*args, **kwargs); v = out.view(); v.flags.writeable = False
        with _L:
            if len(_C) >= MAX:
                _C.clear()
            _C[key] = (a[0], a[1], v); _S["miss"] += 1
        return v
    g.__wrapped__ = fn
    return g


def install(v5):
    if getattr(v5.map_values_with_reference, "__wrapped__", None) is None:
        v5.map_values_with_reference = _wrap(v5.map_values_with_reference, ("reference_uniques", "values"))
    if getattr(v5.map_to_indices, "__wrapped__", None) is None:
        v5.map_to_indices = _wrap(v5.map_to_indices, ())


def stats():
    return dict(_S, entries=len(_C))
