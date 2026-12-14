import os
import sys

sys.setrecursionlimit(10000)


def solve_graph(n, edges):
    """Exact minimum vertex cover size for one graph (n<=40)."""
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    full = (1 << n) - 1

    memo = {}

    def greedy_cover(mask):
        # fast greedy upper bound, computed once per graph at the root:
        # repeatedly take a max-degree vertex
        m = mask
        c = 0
        while m:
            best = -1
            bestd = -1
            mm = m
            while mm:
                b = mm & -mm
                v = b.bit_length() - 1
                d = (adj[v] & m).bit_count()
                if d > bestd:
                    bestd = d
                    best = v
                mm ^= b
            if bestd <= 0:
                break
            c += 1
            m &= ~(1 << best)
        return c

    def matching_lb(mask):
        # size of a greedy maximal matching: a valid lower bound
        m = mask
        c = 0
        while m:
            b = m & -m
            v = b.bit_length() - 1
            nb = adj[v] & m
            if not nb:
                m ^= b
                continue
            b2 = nb & -nb
            c += 1
            m &= ~(b | b2)
        return c

    def kernelize(mask):
        # returns (mask, forced_cover_vertices)
        add = 0
        while True:
            changed = False
            m = mask
            while m:
                b = m & -m
                v = b.bit_length() - 1
                deg = adj[v] & mask
                dcnt = deg.bit_count()
                if dcnt == 0:
                    mask ^= b
                    changed = True
                elif dcnt == 1:
                    # leaf v with neighbour u: some optimum takes u
                    u = (deg & -deg).bit_length() - 1
                    add += 1
                    mask &= ~(1 << u)
                    mask ^= b
                    changed = True
                    break
                m ^= b
            if not changed:
                return mask, add

    def components(mask):
        # split mask into connected components (bitmask list)
        comps = []
        m = mask
        while m:
            b = m & -m
            seed = b.bit_length() - 1
            comp = 0
            stack = 1 << seed
            while stack:
                bb = stack & -stack
                w = bb.bit_length() - 1
                stack ^= bb
                if comp >> w & 1:
                    continue
                comp |= bb
                stack |= adj[w] & m & ~comp
            comps.append(comp)
            m &= ~comp
        return comps

    def f(mask, cap):
        # Exact min cover of the induced subgraph on mask, if it is < cap;
        # otherwise returns cap (pruned: the true value is >= cap).
        # Only exact results (< cap) are memoized.
        if mask == 0:
            return 0
        r = memo.get(mask)
        if r is not None:
            return r if r < cap else cap
        mask, add = kernelize(mask)
        if mask == 0:
            return add if add < cap else cap
        cap -= add
        if cap <= 0:
            return cap + add
        comps = components(mask)
        if len(comps) > 1:
            tot = 0
            for c in comps:
                tot += f(c, cap - tot)
                if tot >= cap:
                    return cap + add
            memo[mask] = tot
            return tot + add
        lb = matching_lb(mask)
        if lb >= cap:
            return cap + add
        # branch on a max-degree vertex
        bestv = -1
        bestd = -1
        m = mask
        while m:
            b = m & -m
            v = b.bit_length() - 1
            d = (adj[v] & mask).bit_count()
            if d > bestd:
                bestd = d
                bestv = v
            m ^= b
        v = bestv
        nb = adj[v] & mask
        # branch 1: take v
        r1 = 1 + f(mask & ~(1 << v), cap - 1)
        best = r1
        # branch 2: take all neighbours of v, only if its lower bound
        # can beat the incumbent
        mask2 = mask & ~(1 << v) & ~nb
        if bestd + matching_lb(mask2) < best:
            r2 = bestd + f(mask2, best - bestd)
            if r2 < best:
                best = r2
        if best < cap:
            memo[mask] = best
        return best + add

    ub = greedy_cover(full)
    return f(full, ub + 1)


def main():
    files = [x for x in os.listdir("/input") if x.endswith(".in")]
    if not files:
        return
    name = files[0]
    with open(os.path.join("/input", name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        edges = []
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if u != v:
                edges.append((u, v))
        out.append(str(solve_graph(n, edges)))
    os.makedirs("/output", exist_ok=True)
    stem = name[:-3]
    with open(os.path.join("/output", stem + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
