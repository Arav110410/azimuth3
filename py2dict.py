"""Reproduce CPython 2.7 dict iteration order for string keys.

Azimuth's concatenate_feature_sets() iterates feature_sets.keys() with no
explicit ordering, so the column order of the training matrix is whatever
CPython 2.7's hash table happened to produce. Python 3 dicts are
insertion-ordered, so a naive port silently permutes the columns and the
model returns plausible-looking but wrong scores.
"""
MASK64 = (1 << 64) - 1

def py2_str_hash(s):
    if len(s) == 0:
        return 0
    x = (ord(s[0]) << 7) & MASK64
    for c in s:
        x = ((1000003 * x) & MASK64) ^ ord(c)
    x &= MASK64
    x ^= len(s)
    if x == MASK64:
        x = MASK64 - 1
    return x

def py2_dict_order(keys):
    """Return keys in CPython 2.7 iteration order."""
    size = 8
    table = [None] * size
    fill = 0
    for key in keys:
        h = py2_str_hash(key)
        mask = size - 1
        i = h & mask
        perturb = h
        while table[i] is not None and table[i][0] != key:
            i = ((i << 2) + i + perturb + 1) & mask
            perturb >>= 5
        if table[i] is None:
            table[i] = (key, h)
            fill += 1
            if fill * 3 >= size * 2:              # CPython 2.7 resize trigger
                minused = fill * 4                # used < 50000 -> *4
                newsize = 8
                while newsize <= minused:
                    newsize <<= 1
                old = [e for e in table if e is not None]
                size = newsize
                mask = size - 1
                table = [None] * size
                for k, kh in old:                 # reinsert in old-slot order
                    j = kh & mask
                    p = kh
                    while table[j] is not None:
                        j = ((j << 2) + j + p + 1) & mask
                        p >>= 5
                    table[j] = (k, kh)
    return [e[0] for e in table if e is not None]
