"""Optimal 15-puzzle distances, with all heuristic data built in memory."""
import gc
import os
import sys
from itertools import combinations, permutations


CELLS = range(16)
GOAL = tuple(range(1, 16)) + (0,)
NEIGHBORS = [tuple(j for j in CELLS if abs(i // 4 - j // 4) + abs(i % 4 - j % 4) == 1)
             for i in CELLS]
BIT = [1 << i for i in CELLS]
ADJACENT = [sum(BIT[j] for j in row) for row in NEIGHBORS]


# Short searches use walking distance so they need not build the larger graphs.
# A base-five digit counts tiles in one line belonging to a given goal line.
HORIZON = 12
SHORT_LIMIT = 28
WEIGHT = [5 ** i for i in CELLS]
walking = None


def walking_table():
    goal = sum(count * WEIGHT[5 * i] for i, count in enumerate((4, 4, 4, 3)))
    distance = {goal: 0}
    queue = [(goal, 3)]
    for state, line in queue:
        depth = distance[state] + 1
        if depth > HORIZON:
            break
        for source in (line - 1, line + 1):
            if not 0 <= source < 4:
                continue
            for target in range(4):
                unit = WEIGHT[4 * source + target]
                if state // unit % 5:
                    child = state - unit + WEIGHT[4 * line + target]
                    if child not in distance:
                        distance[child] = depth
                        queue.append((child, source))
    return distance


def short_distance(board, blank):
    global walking
    if walking is None:
        walking = walking_table()
    rows = cols = 0
    for i, tile in enumerate(board):
        if tile:
            rows += WEIGHT[4 * (i // 4) + (tile - 1) // 4]
            cols += WEIGHT[4 * (i % 4) + (tile - 1) % 4]

    # Row and column distances count distinct slides. A missing key needs
    # more than HORIZON moves on that axis alone.
    get = walking.get
    far = HORIZON + 1

    def visit(z, prev, r, c, budget):
        if budget == 0:
            return True
        budget -= 1
        for j in NEIGHBORS[z]:
            if j == prev:
                continue
            tile = board[j]
            if abs(z - j) == 4:
                dest = (tile - 1) // 4
                nr = r + WEIGHT[4 * (z // 4) + dest] - WEIGHT[4 * (j // 4) + dest]
                nc = c
            else:
                dest = (tile - 1) % 4
                nr = r
                nc = c + WEIGHT[4 * (z % 4) + dest] - WEIGHT[4 * (j % 4) + dest]
            if get(nr, far) + get(nc, far) <= budget:
                board[z] = tile
                if visit(j, z, nr, nc, budget):
                    return True
                board[j] = tile
        return False

    lower = get(rows, far) + get(cols, far)
    # The table is truncated, so a missing entry may lose parity. The
    # blank's checkerboard color relative to cell 15 restores it exactly.
    lower += (lower ^ (blank // 4) ^ blank) & 1
    for limit in range(lower, SHORT_LIMIT + 1, 2):
        if visit(blank, 16, rows, cols, limit):
            return limit
    board[blank] = 0
    return None


def components(empty):
    """Flood-fill blank regions while the pattern tiles stay put."""
    while empty:
        pending = region = empty & -empty
        while pending:
            bit = pending & -pending
            pending ^= bit
            new = ADJACENT[bit.bit_length() - 1] & empty & ~region
            pending |= new
            region |= new
        yield region
        empty ^= region


def reorderings(n):
    # Vertices for the same occupied set and blank region are consecutive,
    # in permutation order. A slide changes the moving cell's sorted rank
    # from i to j. Compute the induced permutation once per pair of ranks.
    orders = list(permutations(range(n)))
    ranks = {order: k for k, order in enumerate(orders)}
    changes = {}
    for i in range(n):
        for j in range(n):
            cells = list(range(n))
            cells.insert(j, cells.pop(i))
            remap = [cells.index(k) for k in range(n)]
            changes[i, j] = [ranks[tuple(remap[k] for k in order)] for order in orders]
    return changes


def pattern_graph(n):
    """Contract free blank moves; each remaining edge costs one tile slide.

    index[blank][packed positions] identifies a vertex. Construct the edges
    for all n! labelings of an occupied set together, not by separate floods.
    """
    changes = reorderings(n)
    index = [[None] * (1 << (4 * n)) for _ in CELLS]
    by_mask = [None] * 65536
    regions = []
    count = 0
    for cells in combinations(CELLS, n):
        mask = sum(BIT[p] for p in cells)
        by_mask[mask] = regions_at = [None] * 16
        # One nibble per position, in tile order.
        if n == 4:
            keys = [a | b << 4 | c << 8 | d << 12 for a, b, c, d in permutations(cells)]
        else:
            keys = [a | b << 4 | c << 8 for a, b, c in permutations(cells)]
        for region in components(65535 ^ mask):
            ids = list(range(count, count + len(keys)))
            count += len(keys)
            regions.append((cells, mask, region))
            for z in CELLS:
                if BIT[z] & region:
                    regions_at[z] = ids
                    row = index[z]
                    for key, node in zip(keys, ids):
                        row[key] = node

    edges = []
    for cells, mask, region in regions:
        columns = []
        for i, p in enumerate(cells):
            for z in NEIGHBORS[p]:
                if BIT[z] & region:
                    # Slide p into z; the new blank is at p.
                    child = mask ^ BIT[p] ^ BIT[z]
                    ids = by_mask[child][p]
                    j = (child & (BIT[z] - 1)).bit_count()
                    if i != j:
                        ids = [ids[k] for k in changes[i, j]]
                    columns.append(ids)
        edges.extend(zip(*columns))
    return index, edges


def distances(graph, targets, blank):
    """Reverse BFS; a byte holds the exact abstract cost from this state."""
    index, edges = graph
    key = sum(p << (4 * i) for i, p in enumerate(targets))
    root = index[blank][key]
    cost = bytearray([255]) * len(edges)
    cost[root] = 0
    queue = [root]
    for node in queue:
        depth = cost[node] + 1
        for other in edges[node]:
            if cost[other] == 255:
                cost[other] = depth
                queue.append(other)
    return index, bytes(cost)


# Three partitions: quadrants, rows and columns. Transform both the goal
# positions and the blank to share distances across symmetric groups.
IDENTITY = tuple(CELLS)
TRANSPOSE = tuple(i % 4 * 4 + i // 4 for i in CELLS)
FLIP_X = tuple(i ^ 3 for i in CELLS)
FLIP_Y = tuple(i ^ 12 for i in CELLS)
QUADRANTS = ((1, 2, 5, 6), (4, 3, 8, 7), (13, 14, 9, 10), (11, 12, 15))
ROWS = tuple(tuple(range(i, min(i + 4, 16))) for i in (1, 5, 9, 13))
COLS = tuple(tuple(TRANSPOSE[t - 1] + 1 for t in row) for row in ROWS)
GROUPS = QUADRANTS + ROWS + COLS
TRANSFORMS = (IDENTITY, FLIP_X, FLIP_Y, IDENTITY) + (IDENTITY,) * 4 + (TRANSPOSE,) * 4


def build_tables():
    # These temporary graphs have no cycles. Avoid repeated GC scans while
    # constructing them; restore the caller's GC setting even on failure.
    enabled = gc.isenabled()
    gc.disable()
    try:
        graphs = {n: pattern_graph(n) for n in (3, 4)}
        tables = []
        shared = {}
        for tiles, transform in zip(GROUPS, TRANSFORMS):
            graph = graphs[len(tiles)]
            targets = tuple(transform[t - 1] for t in tiles)
            blank = transform[15]
            # Reflected corner blocks have the same goal blank region.
            key = sum(p << (4 * i) for i, p in enumerate(targets))
            root = (len(tiles), graph[0][blank][key])
            if root not in shared:
                shared[root] = distances(graph, targets, blank)
            tables.append(shared[root])
        return tables
    finally:
        if enabled:
            gc.enable()


def move_lists(tables):
    # Only one group per partition changes on a slide. In every other
    # group's graph the slide is free and stays in the same blank region.
    layouts = []
    for base in (0, 4, 8):
        layout = [None] * 16
        for g in range(base, base + 4):
            index, cost = tables[g]
            for i, tile in enumerate(GROUPS[g]):
                layout[tile] = (g, 4 * i, TRANSFORMS[g], index, cost)
        layouts.append(layout)

    def updates(z, j, tile):
        result = ()
        for layout in layouts:
            g, shift, transform, index, cost = layout[tile]
            delta = (transform[z] - transform[j]) << shift
            result += (g, delta, index[transform[j]], cost)
        return result

    moves = []
    for z in CELLS:
        # Prefer horizontal slides, retaining cell order for ties.
        neighbors = sorted(NEIGHBORS[z], key=lambda j: abs(z - j))
        edges = [(j, [None] + [updates(z, j, t) for t in range(1, 16)])
                 for j in neighbors]
        moves.append([[edge for edge in edges if edge[0] != prev] for prev in range(17)])
    return moves


def pattern_distance(board, blank, tables, moves):
    keys, values = [], []
    positions = [board.index(t) for t in CELLS]
    for tiles, transform, (index, cost) in zip(GROUPS, TRANSFORMS, tables):
        key = sum(transform[positions[t]] << (4 * i) for i, t in enumerate(tiles))
        keys.append(key)
        values.append(cost[index[transform[blank]][key]])

    def search(z, prev, left, blocks, rows, cols):
        # All groups have cost zero at budget zero: every tile is home.
        if left == 0:
            return True
        if left > 12 and z in (5, 6, 9, 10):
            # Cache only high-branching interior positions. The four keys
            # identify every tile. A previous visit with at least this much
            # budget dominates, even from a smaller IDA* limit. A solution
            # that needs the skipped reversal would contain a removable loop.
            state = (keys[0], keys[1], keys[2], keys[3])
            if seen.get(state, -1) >= left:
                return False
            seen[state] = left

        left -= 1
        for j, changes in moves[z][prev]:
            tile = board[j]
            a, da, ia, ca, b, db, ib, cb, c, dc, ic, cc = changes[tile]
            # Unroll the three incremental bounds: check each sum before
            # paying for the next lookup or mutating any part of the board.
            ka, va = keys[a], values[a]
            na = ka + da
            qa = ca[ia[na]]
            new_blocks = blocks - va + qa
            if new_blocks > left:
                continue
            kb, vb = keys[b], values[b]
            nb = kb + db
            qb = cb[ib[nb]]
            new_rows = rows - vb + qb
            if new_rows > left:
                continue
            kc, vc = keys[c], values[c]
            nc = kc + dc
            qc = cc[ic[nc]]
            new_cols = cols - vc + qc
            if new_cols > left:
                continue

            keys[a], values[a] = na, qa
            keys[b], values[b] = nb, qb
            keys[c], values[c] = nc, qc
            # A half-board can use two blocks while the other half uses
            # two lines. Each of these four extra covers is also disjoint.
            if (values[0] + values[1] + values[6] + values[7] <= left
                    and values[2] + values[3] + values[4] + values[5] <= left
                    and values[0] + values[2] + values[10] + values[11] <= left
                    and values[1] + values[3] + values[8] + values[9] <= left):
                board[z] = tile  # The slot at the current blank is never read.
                if search(j, z, left, new_blocks, new_rows, new_cols):
                    return True
                board[j] = tile
            keys[a], values[a] = ka, va
            keys[b], values[b] = kb, vb
            keys[c], values[c] = kc, vc
        return False

    # Each slide changes exactly one tile's checkerboard color. All covers
    # have solution parity, so IDA* can skip alternate limits.
    sums = [sum(values[i:i+4]) for i in (0, 4, 8)]
    limit = max(*sums,
                values[0] + values[1] + values[6] + values[7],
                values[2] + values[3] + values[4] + values[5],
                values[0] + values[2] + values[10] + values[11],
                values[1] + values[3] + values[8] + values[9])
    seen = {}
    while True:
        if search(blank, 16, limit, *sums):
            seen.clear()  # Do not retain a large cache in the recursive closure.
            return limit
        limit += 2


patterns = None


def solve(start):
    global patterns
    board = list(start)
    if tuple(board) == GOAL:
        return 0
    blank = board.index(0)
    if patterns is None:
        manhattan = sum(abs(i // 4 - (t - 1) // 4) + abs(i % 4 - (t - 1) % 4)
                        for i, t in enumerate(board) if t)
        if manhattan <= 24:
            answer = short_distance(board, blank)
            if answer is not None:
                return answer
        tables = build_tables()
        patterns = tables, move_lists(tables)
    return pattern_distance(board, blank, *patterns)


def answers(data):
    tiles = list(map(int, data.split()))
    return ''.join(f'{solve(tiles[i:i+16])}\n' for i in range(0, len(tiles), 16))


def batch(src):
    if not os.path.isdir(src):
        return
    files = sorted(name for name in os.listdir(src) if os.path.isfile(os.path.join(src, name)))
    inputs = [name for name in files if name.endswith('.in')]
    if not inputs and len(files) == 1:
        inputs = files
    if not inputs:
        return
    dst = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(dst, exist_ok=True)
    for name in inputs:
        with open(os.path.join(src, name), 'rb') as source:
            result = answers(source.read())
        with open(os.path.join(dst, os.path.splitext(name)[0] + '.out'), 'w') as out:
            out.write(result)


def main():
    # Explicit file first, then runner directory, then stdin or /input.
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'rb') as source:
            sys.stdout.write(answers(source.read()))
    elif 'MAKEFUN_INPUT_DIR' in os.environ:
        batch(os.environ['MAKEFUN_INPUT_DIR'])
    else:
        data = sys.stdin.buffer.read()
        if data.strip():
            sys.stdout.write(answers(data))
        else:
            batch('/input')


if __name__ == '__main__':
    main()
