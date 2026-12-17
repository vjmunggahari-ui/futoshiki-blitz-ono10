"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles from the single file in /input and
writes the solved grids to /output/<stem>.out. When /input holds no
file it reads stdin and writes stdout instead (the local sample check);
in grading stdin is closed and stdout is not read, so the file path is
the one that counts.

Method
------
Each cell's possible values are a bitmask (bit v-1 set means value v is
still possible). Constraint propagation is queue-driven: when a cell
shrinks it is queued, a singleton removes its value from its row and
column, and each inequality a < b trims a below b's largest remaining
value and b above a's smallest, which carries bounds through empty
cells along inequality chains.

Whenever propagation settles, the rows and columns that changed since
their last scan (the "dirty" units) are checked for two further
deductions: hidden singles (a value that fits in only one cell of a
unit is placed there) and naked pairs (two cells of a unit holding the
same two values remove those values from the unit's other cells).
Units whose cells have not changed cannot gain either deduction, so
they are not rescanned.

Search branches on the open cell with the fewest remaining values
(MRV), breaking ties toward the cell with the most open row/column
neighbours and inequality links, copying the domain list per branch.
Everything is deterministic: fixed scan orders, values tried in
increasing order, no randomness.

Measured on self-generated minimal-clue puzzles, the hidden-single /
naked-pair scans cut branch nodes by more than an order of magnitude
against propagation alone, which is what makes minimal-clue 7x7 and
8x8 batches cheap. Stronger deductions that were tried and dropped
because they cost more CPU than they saved: hidden pairs, branching
on value placements, and least/most-constraining value ordering.
"""

import os
import sys

# Lookup tables for 8-bit domain masks (values 1..8): population count,
# and the index of the lowest / highest set bit. Computed, not stored
# puzzle data.
POPCOUNT = tuple(bin(mask).count("1") for mask in range(256))
LOWEST = tuple((mask & -mask).bit_length() - 1 if mask else 0
               for mask in range(256))
HIGHEST = tuple(mask.bit_length() - 1 for mask in range(256))

# Per-size board structure, built once and reused across the batch:
# peers, units (rows then columns), each cell's row/column unit id,
# the full domain mask, and inequality trim masks (low[k] keeps value
# indices < k, high[k] keeps value indices > k).
_STRUCTURES = {}


def structures(n):
    cached = _STRUCTURES.get(n)
    if cached is not None:
        return cached
    peers = []
    for r in range(n):
        for c in range(n):
            peers.append(tuple(
                [r * n + cc for cc in range(n) if cc != c]
                + [rr * n + c for rr in range(n) if rr != r]))
    units = ([tuple(r * n + c for c in range(n)) for r in range(n)]
             + [tuple(r * n + c for r in range(n)) for c in range(n)])
    unit_row = [i // n for i in range(n * n)]
    unit_col = [n + i % n for i in range(n * n)]
    full = (1 << n) - 1
    low = tuple((1 << k) - 1 for k in range(n + 1))
    high = tuple(full ^ ((1 << (k + 1)) - 1) for k in range(n + 1))
    cached = (peers, units, unit_row, unit_col, full, low, high)
    _STRUCTURES[n] = cached
    return cached


def solve_puzzle(n, givens, inequalities):
    """Return the solved grid as a flat list of values 1..n (row-major).

    givens is a flat list (0 for empty); inequalities is a list of
    (smaller_cell, larger_cell) flat indices. Puzzles are guaranteed
    to have exactly one solution.
    """
    cells = n * n
    peers, units, unit_row, unit_col, full, low, high = structures(n)

    # smaller[i]: cells that must exceed i; larger[i]: cells below i.
    # None when a cell has no such link (most cells, in sparse puzzles).
    smaller = [None] * cells
    larger = [None] * cells
    for a, b in inequalities:
        if smaller[a] is None:
            smaller[a] = [b]
        else:
            smaller[a].append(b)
        if larger[b] is None:
            larger[b] = [a]
        else:
            larger[b].append(a)

    popcount = POPCOUNT
    lowest = LOWEST
    highest = HIGHEST

    def propagate(dom, stack, dirty):
        """Shrink domains in place, starting from the queued cells.

        dirty is the set of unit ids whose cells changed and which
        therefore need a hidden-single / naked-pair rescan, or None
        when every unit is already marked dirty. Returns False on a
        contradiction (an emptied domain).
        """
        # Local bindings for the hot loop.
        peers_l = peers
        smaller_l = smaller
        larger_l = larger
        unit_row_l = unit_row
        unit_col_l = unit_col
        in_queue = bytearray(cells)
        for i in stack:
            in_queue[i] = 1
        while stack:
            i = stack.pop()
            in_queue[i] = 0
            d = dom[i]
            if d == 0:
                return False
            if d & (d - 1) == 0:
                # Singleton: its value leaves the row and column.
                remove = ~d
                for p in peers_l[i]:
                    pd = dom[p]
                    if pd & d:
                        pd &= remove
                        if pd == 0:
                            return False
                        dom[p] = pd
                        if dirty is not None:
                            dirty.add(unit_row_l[p])
                            dirty.add(unit_col_l[p])
                        if not in_queue[p]:
                            in_queue[p] = 1
                            stack.append(p)
            links = smaller_l[i]
            if links:
                # i < other, so other must exceed i's smallest value.
                trim = high[lowest[d]]
                for o in links:
                    od = dom[o]
                    trimmed = od & trim
                    if trimmed != od:
                        if trimmed == 0:
                            return False
                        dom[o] = trimmed
                        if dirty is not None:
                            dirty.add(unit_row_l[o])
                            dirty.add(unit_col_l[o])
                        if not in_queue[o]:
                            in_queue[o] = 1
                            stack.append(o)
            links = larger_l[i]
            if links:
                # other < i, so other must stay below i's largest value.
                trim = low[highest[d]]
                for o in links:
                    od = dom[o]
                    trimmed = od & trim
                    if trimmed != od:
                        if trimmed == 0:
                            return False
                        dom[o] = trimmed
                        if dirty is not None:
                            dirty.add(unit_row_l[o])
                            dirty.add(unit_col_l[o])
                        if not in_queue[o]:
                            in_queue[o] = 1
                            stack.append(o)
        return True

    def scan_units(dom, unit_ids):
        """Hidden singles and naked pairs over the given units.

        Returns (assignments, trims): cell -> value bit to place, and
        cell -> mask of values to keep. Returns None if one cell would
        have to hold two different hidden-single values.
        """
        assign = {}
        trims = {}
        for uid in unit_ids:
            unit = units[uid]
            once = 0    # values seen in at least one cell
            twice = 0   # values seen in at least two cells
            singles = 0  # values already placed in the unit
            pair_masks = []
            pairs = []
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
                if d & (d - 1) == 0:
                    singles |= d
                elif popcount[d] == 2:
                    if d in pair_masks:
                        if d not in pairs:
                            pairs.append(d)
                    else:
                        pair_masks.append(d)
            # Values occurring in exactly one cell, not yet placed.
            hidden = once & ~twice & ~singles
            while hidden:
                bit = hidden & -hidden
                hidden ^= bit
                for i in unit:
                    if dom[i] & bit:
                        if i in assign and assign[i] != bit:
                            return None
                        assign[i] = bit
                        break
            # Naked pairs: their two values leave the unit's other cells.
            for pair in pairs:
                for i in unit:
                    d = dom[i]
                    if d != pair and d & pair:
                        trims[i] = trims.get(i, full) & ~pair
        return assign, trims

    def search(dom, dirty):
        while True:
            # MRV: the open cell with the fewest remaining values. A
            # two-value cell is as good as it gets, so stop there and
            # skip the tie-break; otherwise collect every tied cell.
            best = -1
            best_size = n + 1
            best_mask = 0
            ties = None
            for i, d in enumerate(dom):
                size = popcount[d]
                if 1 < size < best_size:
                    best = i
                    best_size = size
                    best_mask = d
                    ties = [i]
                    if size == 2:
                        ties = None
                        break
                elif size == best_size and size > 1:
                    ties.append(i)
            if best < 0:
                return dom  # every cell is a singleton: solved

            scanned = scan_units(dom, dirty)
            dirty = set()
            if scanned is None:
                return None
            assign, trims = scanned
            changed = []
            for i, bit in assign.items():
                if dom[i] != bit:
                    dom[i] = bit
                    changed.append(i)
            for i, keep in trims.items():
                if i in assign:
                    continue
                nd = dom[i] & keep
                if nd == 0:
                    return None
                if nd != dom[i]:
                    dom[i] = nd
                    changed.append(i)
            if changed:
                for i in changed:
                    dirty.add(unit_row[i])
                    dirty.add(unit_col[i])
                if not propagate(dom, changed, dirty):
                    return None
                continue
            break

        if ties is not None and len(ties) > 1:
            # Tie-break: most open row/column neighbours (the cells a
            # guess here constrains) plus inequality links.
            row_open = [0] * n
            col_open = [0] * n
            for i, d in enumerate(dom):
                if popcount[d] > 1:
                    row_open[unit_row[i]] += 1
                    col_open[unit_col[i] - n] += 1
            best = max(ties, key=lambda i: (
                row_open[unit_row[i]] + col_open[unit_col[i] - n]
                + (len(smaller[i]) if smaller[i] else 0)
                + (len(larger[i]) if larger[i] else 0)))
            best_mask = dom[best]

        mask = best_mask
        while mask:
            bit = mask & -mask
            mask ^= bit
            child = dom.copy()
            child[best] = bit
            # Only units containing a cell changed by this guess (the
            # branch cell's units, plus whatever propagation shrinks)
            # can gain a new hidden single or naked pair.
            dirty_child = {unit_row[best], unit_col[best]}
            if propagate(child, [best], dirty_child):
                solved = search(child, dirty_child)
                if solved is not None:
                    return solved
        return None

    dom = [full] * cells
    init = []
    seen = bytearray(cells)
    for i, v in enumerate(givens):
        if v:
            dom[i] = 1 << (v - 1)
            seen[i] = 1
            init.append(i)
    for a, b in inequalities:
        if not seen[a]:
            seen[a] = 1
            init.append(a)
        if not seen[b]:
            seen[b] = 1
            init.append(b)
    # Every unit starts dirty, so propagation need not track changes.
    if not propagate(dom, init, None):
        return [0] * cells
    solved = search(dom, set(range(2 * n)))
    if solved is None:
        return [0] * cells
    return [highest[d] + 1 for d in solved]


def solve_batch(data):
    """Solve every puzzle in the input bytes; return output bytes."""
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    pos = 1
    out = bytearray()
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        cells = n * n
        givens = nums[pos:pos + cells]
        pos += cells
        inequalities = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            inequalities.append((r1 * n + c1, r2 * n + c2))
        grid = solve_puzzle(n, givens, inequalities)
        # Values are single digits 1..8: digit, space, ..., newline.
        idx = 0
        for _ in range(n):
            for c in range(n):
                if c:
                    out.append(32)  # space
                out.append(48 + grid[idx])
                idx += 1
            out.append(10)  # newline
    return bytes(out)


def main():
    try:
        names = sorted(name for name in os.listdir("/input")
                       if name.endswith(".in"))
    except OSError:
        names = []
    if names:
        for name in names:
            with open("/input/" + name, "rb") as fh:
                result = solve_batch(fh.read())
            out_path = "/output/" + name[:-3] + ".out"
            try:
                with open(out_path, "wb") as fh:
                    fh.write(result)
            except OSError:
                os.makedirs("/output", exist_ok=True)
                with open(out_path, "wb") as fh:
                    fh.write(result)
    else:
        sys.stdout.buffer.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
