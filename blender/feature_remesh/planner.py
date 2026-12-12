"""Conforming grids on a coarse cage with feature rails and shared strip counts."""

import heapq
from itertools import pairwise

import numpy as np
from mathutils.kdtree import KDTree

from .detail import unit
from .guided import values


def edge_keys(a, b):
    return (np.minimum(a, b).astype(np.uint64) << 32) | np.maximum(a, b).astype(
        np.uint64
    )


class Sets:
    def __init__(self, n):
        self.parent = list(range(n))

    def root(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[b] = a


def edge_table(cells):
    keys, inverse = np.unique(
        edge_keys(cells, np.roll(cells, -1, axis=1)), return_inverse=True
    )
    return np.column_stack((keys >> 32, keys & 0xFFFFFFFF)).astype(
        np.int32
    ), inverse.reshape(cells.shape)


def traced_guides(xyz, edges, lines):
    """Trace each guide segment on the cage, biasing travel toward its centerline."""
    marked = np.zeros(len(edges), bool)
    if not lines:
        return marked
    tree = KDTree(len(xyz))
    for i, p in enumerate(xyz):
        tree.insert(p, i)
    tree.balance()
    links = [[] for _ in xyz]
    for i, (a, b) in enumerate(edges):
        length = np.linalg.norm(xyz[a] - xyz[b])
        links[a].append((b, i, length))
        links[b].append((a, i, length))
    # Backtracking between successive samples can leave spurs on a closed
    # guide. Cancel reversed traversals within each cyclic curve component.
    anchors = {}
    segments = []
    for p, q, w in lines:
        ends = tuple(tuple(point) for point in (p, q))
        for endpoint in ends:
            anchors.setdefault(endpoint, len(anchors))
        segments.append(tuple(anchors[e] for e in ends))
    components = Sets(len(anchors))
    for a, b in segments:
        components.join(a, b)
    degree = np.bincount(np.array(segments).ravel())
    open_components = {components.root(i) for i in np.flatnonzero(degree != 2)}
    cycles = {}
    for (p, q, w), (first, _) in zip(lines, segments):
        root = components.root(first)
        cyclic = root not in open_components
        if cyclic:
            visited = cycles.setdefault(root, set())
        if w <= 0:
            continue
        p, q = np.asarray(p), np.asarray(q)
        start, end = tree.find(p)[1], tree.find(q)[1]
        if start == end:
            continue
        d = q - p
        d2 = max(float(d @ d), 1e-20)
        scale = max(np.sqrt(d2), np.linalg.norm(xyz[start] - xyz[end]), 1e-12)
        todo = [(0.0, start)]
        costs = {start: 0.0}
        prev = {}
        while todo:
            cost, v = heapq.heappop(todo)
            if cost != costs[v]:
                continue
            if v == end:
                while v != start:
                    v, e = prev[v]
                    if cyclic:
                        if e in visited:
                            visited.remove(e)
                        else:
                            visited.add(e)
                    else:
                        marked[e] = True
                break
            for other, e, length in links[v]:
                mid = (xyz[v] + xyz[other]) * 0.5 - p
                offset = mid - d * np.clip(mid @ d / d2, 0, 1)
                value = cost + length * (1 + 3 * w * np.linalg.norm(offset) / scale)
                if value < costs.get(other, float("inf")) and value <= 10 * scale:
                    costs[other] = value
                    prev[other] = (v, e)
                    heapq.heappush(todo, (value, other))
    for path in cycles.values():
        marked[list(path)] = True
    return marked


def feature_rails(xyz, cells, edges, ids, lines, sharp):
    artist = traced_guides(xyz, edges, lines)
    marked = artist.copy()
    if sharp:
        points = xyz[cells]
        normals = unit(
            np.cross(points[:, 2] - points[:, 0], points[:, 3] - points[:, 1])
        )
        total = np.zeros((len(edges), 3))
        np.add.at(total, ids.ravel(), np.repeat(normals, 4, axis=0))
        uses = np.bincount(ids.ravel(), minlength=len(edges))
        # Dihedral hysteresis grows salient chains into less pronounced bends.
        magnitude = np.linalg.norm(total, axis=1)
        strong = (uses == 2) & (magnitude < 2 * np.cos(np.deg2rad(17.5)))
        weak = (uses == 2) & (magnitude < 2 * np.cos(np.deg2rad(9.0)))
        for _ in range(4):
            incident = np.bincount(edges[strong].ravel(), minlength=len(xyz))
            strong |= weak & ((incident[edges] == 1).any(axis=1))
        marked |= strong
    return marked, artist


def collar_cycles(xyz, cells, edges, ids, rails, open_paths=False, trim=True):
    """Insert a quad ribbon on each side of a simple rail, with kite caps at open ends."""
    degree = np.bincount(edges[rails].ravel(), minlength=len(xyz))
    uses = np.bincount(ids.ravel(), minlength=len(edges))
    components = Sets(len(xyz))
    for a, b in edges[rails]:
        components.join(a, b)
    invalid = {
        components.root(i)
        for i in np.flatnonzero(
            (degree > 2) if open_paths else ((degree != 2) & (degree > 0))
        )
    }
    if open_paths:
        roots, sizes = np.unique(
            [components.root(a) for a in edges[rails, 0]], return_counts=True
        )
        invalid.update(roots[sizes < 4])
    for v in np.unique(edges[uses != 2]):
        if not open_paths or degree[v] != 1:
            invalid.add(components.root(v))
    closed = rails.copy()
    closed[rails] = [components.root(a) not in invalid for a in edges[rails, 0]]
    if not closed.any():
        return xyz, cells, np.arange(len(xyz)), 0
    left = np.argsort(ids.ravel(), kind="stable")
    left = left[:-1][ids.ravel()[left[:-1]] == ids.ravel()[left[1:]]]
    order = np.argsort(ids.ravel(), kind="stable")
    right = order[1:][ids.ravel()[order[:-1]] == ids.ravel()[order[1:]]]
    sectors = Sets(cells.size)
    inner = cells.copy()

    def following(k):
        return k // 4 * 4 + (k + 1) % 4

    # One inset vertex for each connected corner fan on either side of a rail.
    for a, b in zip(left, right):
        if not closed[ids.ravel()[a]]:
            sectors.join(a, following(b))
            sectors.join(following(a), b)
    boundary = np.zeros(len(xyz), bool)
    boundary[edges[closed]] = True
    boundary[degree == 1] = False
    corners = np.flatnonzero(boundary[cells.ravel()])
    roots = np.array([sectors.root(k) for k in corners])
    _, inv = np.unique(roots, return_inverse=True)
    centers = xyz[cells].mean(axis=1)
    origin = xyz[cells.ravel()[corners]]
    n = inv.max() + 1
    offset = np.zeros((n, 3))
    np.add.at(offset, inv, centers[corners // 4] - origin)
    offset /= np.bincount(inv)[:, None]
    inset = np.empty((n, 3))
    inset[inv] = origin
    if open_paths:
        # Remove longitudinal drift from the inset on unequal neighboring
        # faces. The resulting band spreads across the curve on each side.
        active = edges[closed]
        starts = active.ravel()
        ends = active[:, ::-1].ravel()[np.argsort(starts, kind="stable")]
        counts = np.bincount(starts, minlength=len(xyz))
        first = np.r_[0, np.cumsum(counts)]
        vertices = np.flatnonzero(counts == 2)
        neighbors = ends[first[vertices, None] + np.arange(2)]
        directions = unit(xyz[neighbors] - xyz[vertices, None])
        tangent = np.zeros_like(xyz)
        tangent[vertices] = unit(directions[:, 0] - directions[:, 1])
        axes = np.empty_like(offset)
        axes[inv] = tangent[cells.ravel()[corners]]
        offset -= axes * (offset * axes).sum(axis=1)[:, None]
    inset += (0.62 if open_paths else 0.32) * offset
    inner.ravel()[corners] = len(xyz) + inv
    side = np.flatnonzero(closed[ids.ravel()])
    next_side = following(side)
    strips = np.column_stack(
        (
            cells.ravel()[side],
            cells.ravel()[next_side],
            inner.ravel()[next_side],
            inner.ravel()[side],
        )
    )
    owners = np.empty(n, np.int32)
    owners[inv] = cells.ravel()[corners]
    if open_paths:
        # Each end has two triangular half-strips. Join them across the last
        # spine edge to form one kite, keeping the original tip and boundary.
        tips = strips[:, 0] == strips[:, 3]
        opposite = strips[:, 1] == strips[:, 2]
        caps_out = strips[tips]
        caps_in = strips[opposite]
        caps_out = caps_out[np.argsort(caps_out[:, 0])]
        caps_in = caps_in[np.argsort(caps_in[:, 1])]
        if len(caps_out):
            outer = caps_out[:, 2]
            inner_cap = caps_in[:, 3]
            direction = xyz[caps_out[:, 0]] - xyz[caps_out[:, 1]]
            inset[outer - len(xyz)] += 0.23 * direction
            inset[inner_cap - len(xyz)] += 0.23 * direction
        caps = np.column_stack(
            (caps_out[:, 0], caps_in[:, 3], caps_out[:, 1], caps_out[:, 2])
        )
        strips = np.vstack((strips[~(tips | opposite)], caps))
    coords = np.vstack((xyz, inset))
    combined = np.vstack((inner, strips))
    lineage = np.r_[np.arange(len(xyz)), owners]
    if open_paths:
        # Acute turns and short intersecting offsets can make a strip fold.
        # Drop only the affected paths before sharing their interval counts.
        original = xyz[lineage]
        # Scale the inset locally where moving a corner would fold an inner
        # cage face. Each moved vertex belongs to just one side of the rail.
        coords = bounded_move(original, coords, inner)
        ring = coords[combined]
        sides = np.roll(ring, -1, axis=1) - ring
        turns = np.cross(np.roll(sides, 1, axis=1), sides)
        folded = ((turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) <= 0).any(
            axis=1
        )
        # A positive but almost collinear cap can flip when the new points
        # are lifted onto a curved source. Trim those ends on the cage.
        strips_sides = sides[len(inner) :]
        strips_turns = turns[len(inner) :]
        lengths = np.linalg.norm(strips_sides, axis=2)
        cos_normal = unit(strips_turns.sum(axis=1))
        sin_angle = (strips_turns * cos_normal[:, None]).sum(axis=2) / np.maximum(
            lengths * np.roll(lengths, 1, axis=1), 1e-30
        )
        folded[len(inner) :] |= (sin_angle.min(axis=1) < 0.06) | (
            lengths.min(axis=1) < 0.045 * lengths.max(axis=1)
        )
        problem = np.unique(lineage[combined[folded]])
        blocked = {components.root(v) for v in problem if boundary[v] or degree[v] == 1}
        if blocked:
            keep = closed.copy()
            keep[closed] = [components.root(v) not in blocked for v in edges[closed, 0]]
            if trim:
                keep = closed & ~np.isin(edges, problem).any(axis=1)
            return collar_cycles(
                xyz, cells, edges, ids, keep, open_paths=True, trim=False
            )
    return coords, combined, lineage, len(strips)


class CageDensityError(ValueError):
    """A connected strip would concentrate the remaining quad budget."""

    def __init__(self, cage_faces, target):
        self.factor = 0.97 * target / cage_faces
        super().__init__("Shared strip counts concentrate subdivisions in one region.")


def intervals(xyz, cells, edges, ids, target, *, rebalance=False, check_density=False):
    sets = Sets(len(edges))
    for a, b, c, d in ids:
        sets.join(a, c)
        sets.join(b, d)
    _, group = np.unique([sets.root(i) for i in range(len(edges))], return_inverse=True)
    length = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)
    # The geometric mean minimizes squared log stretch across a strip.
    mean = np.exp(
        np.bincount(group, np.log(np.maximum(length, 1e-20))) / np.bincount(group)
    )
    g, h = group[ids[:, 0]], group[ids[:, 1]]
    if rebalance:
        # An interval count belongs to the entire connected strip. Resolve the
        # preferred ratio of crossing strip counts jointly, so a long panel
        # does not inherit narrow, stretched cells from a distant short edge.
        sides = length[ids]
        along, across = (0.5 * (sides[:, :2] + sides[:, 2:])).T
        q = xyz[cells]
        area = np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)
        weight = np.sqrt(area / max(np.median(area), 1e-30)).clip(0.25, 4)
        weight[g == h] = 0
        log_ratio = np.log(np.maximum(along, 1e-30) / np.maximum(across, 1e-30))
        log_ratio = log_ratio.clip(-np.log(6), np.log(6))
        mass = np.bincount(g, weight, len(mean)) + np.bincount(h, weight, len(mean))
        prior = np.log(mean)
        log_count = prior.copy()
        for _ in range(12):
            wanted = np.bincount(g, weight * (log_count[h] + log_ratio), len(mean))
            wanted += np.bincount(h, weight * (log_count[g] - log_ratio), len(mean))
            shift = (wanted - mass * prior) / np.maximum(1.5 * mass, 1e-30)
            log_count = prior + np.clip(shift, -0.65, 0.65)
        mean = np.exp(log_count)
    low = 0.0
    high = np.sqrt(target / (mean[g] * mean[h]).sum()) * 2

    def counts(scale):
        return np.clip(np.rint(mean * scale), 1, 128).astype(np.int32)

    def area(ns):
        return int(np.dot(ns[g].astype(np.int64), ns[h]))

    def balance(fixed=None, fixed_count=0):
        lower, upper = low, high
        candidate = counts(lower)
        if fixed is not None:
            candidate[fixed] = fixed_count
        for _ in range(30 if rebalance else 32):
            scale = (lower + upper) * 0.5
            trial = counts(scale)
            if fixed is not None:
                trial[fixed] = fixed_count
            n = area(trial)
            if abs(n - target) < abs(area(candidate) - target):
                candidate = trial
            if n < target:
                lower = scale
            else:
                upper = scale
        return candidate

    def adjust(best):
        current = area(best)
        for _ in range(64 if rebalance else 32):
            direction = 1 if current < target else -1
            if current == target:
                break
            grad = np.bincount(g, best[h], len(best)) + np.bincount(
                h, best[g], len(best)
            )
            change = direction * grad + np.bincount(g[g == h], minlength=len(best))
            score = np.abs(current + change - target)
            score[(best + direction < 1) | (best + direction > 128)] = np.inf
            j = int(np.argmin(score))
            if score[j] >= abs(current - target):
                break
            best[j] += direction
            current += int(change[j])
        return best

    best = adjust(balance())
    if abs(area(best) - target) > 0.02 * target:
        # A single strip can wind around most of a high-genus object. Try
        # either integer choice for that strip while rebalancing the others.
        # A closed artist guide can also create one of these dominant strips.
        weight = np.bincount(g, minlength=len(best)) + np.bincount(
            h, minlength=len(best)
        )
        heavy = np.argsort(-weight)[:4]
        for i in heavy:
            for n in range(max(1, best[i] - 1), min(128, best[i] + 1) + 1):
                trial = adjust(balance(i, n))
                if abs(area(trial) - target) < abs(area(best) - target):
                    best = trial
                if abs(area(best) - target) <= 0.005 * target:
                    break
            if abs(area(best) - target) <= 0.005 * target:
                break
        print(
            f"B-remesh strip budget {area(best):,}; largest strip spans {weight[heavy[0]]:,} patch directions",
            flush=True,
        )
    if check_density and len(cells) < 0.93 * target:
        # Each cage face already supplies one quad. Compare the allocation
        # along each continuous strip with the surface area it actually spans.
        # Count both directions consistently when a strip meets itself.
        area = np.linalg.norm(
            np.cross(
                xyz[cells[:, 2]] - xyz[cells[:, 0]], xyz[cells[:, 3]] - xyz[cells[:, 1]]
            ),
            axis=1,
        )
        demand = 1 + (target - len(cells)) * area / max(area.sum(), 1e-30)
        allocated = best[g] * best[h]
        planned = np.bincount(g, allocated, len(best)) + np.bincount(
            h, allocated, len(best)
        )
        expected = np.bincount(g, demand, len(best)) + np.bincount(h, demand, len(best))
        if ((planned > 1.75 * expected) & (planned - expected > 0.025 * target)).any():
            raise CageDensityError(len(cells), target)
    return best[group]


def tessellate(xyz, cells, edges, ids, counts, rail_keys, outline_keys, *, face_values=None):
    """Share edge sample indices across charts, including reversed and non-square grids."""
    pieces = [xyz]
    seeds = [np.arange(len(xyz))[:, None].repeat(4, axis=1)]
    off = len(xyz)
    starts = np.r_[off, off + np.cumsum(counts - 1)]
    rail_pairs = []
    outline_pairs = []
    edge_is_outline = np.isin(edge_keys(edges[:, 0], edges[:, 1]), outline_keys)
    edge_is_rail = np.isin(edge_keys(edges[:, 0], edges[:, 1]), rail_keys)
    # A scalar at each shared corner controls transverse spacing. Using the
    # same knots on either side of a chart edge keeps the grid conforming.
    proximity = np.zeros(len(xyz), np.float32)
    if edge_is_outline.any():
        proximity[edges[edge_is_outline]] = 1.0
        for _ in range(2):
            neighbor = proximity[edges[:, ::-1]].ravel() * 0.45
            np.maximum.at(proximity, edges.ravel(), neighbor)
    # Pack edges in edge-index order so each shared rail is emitted just once.
    edge_id = np.repeat(np.arange(len(edges)), counts - 1)
    if len(edge_id):
        fraction = (np.arange(len(edge_id)) + len(xyz) - starts[edge_id] + 1) / counts[
            edge_id
        ]
        a, b = edges[edge_id].T
        fraction += 0.5 * (proximity[b] - proximity[a]) * fraction * (1 - fraction)
        pieces.append(xyz[a] + fraction[:, None] * (xyz[b] - xyz[a]))
        seeds.append(np.column_stack((a, b, a, b)))
    for e in np.flatnonzero(edge_is_rail):
        chain = np.r_[edges[e, 0], np.arange(starts[e], starts[e + 1]), edges[e, 1]]
        rail_pairs.extend(pairwise(chain))
        if edge_is_outline[e]:
            outline_pairs.extend(pairwise(chain))
    off = int(starts[-1])
    quads = []
    child_values = []
    sizes = counts[ids[:, :2]]
    for w, h in np.unique(sizes, axis=0):
        group = np.flatnonzero((sizes == [w, h]).all(axis=1))
        if face_values is not None:
            child_values.append(np.repeat(face_values[group], w * h))
        vs = cells[group]
        grid = np.empty((len(vs), h + 1, w + 1), np.int32)
        for k in range(4):
            e = ids[group, k]
            n = counts[e[0]]
            line = np.empty((len(e), n + 1), np.int32)
            line[:, 0], line[:, -1] = edges[e].T
            line[:, 1:-1] = starts[e, None] + np.arange(n - 1)
            reverse = vs[:, k] != edges[e, 0]
            line[reverse] = line[reverse, ::-1]
            if k == 0:
                grid[:, 0, :] = line
            elif k == 1:
                grid[:, :, -1] = line
            elif k == 2:
                grid[:, -1, :] = line[:, ::-1]
            else:
                grid[:, :, 0] = line[:, ::-1]
        if w > 1 and h > 1:
            u, v = np.meshgrid(np.arange(1, w) / w, np.arange(1, h) / h)
            if edge_is_outline.any():
                a, b, c, d = proximity[vs].T[:, :, None, None]
                along_u = (b - a) * (1 - v) + (c - d) * v
                along_v = (d - a) * (1 - u) + (c - b) * u
                u, v = u + 0.5 * along_u * u * (1 - u), v + 0.5 * along_v * v * (1 - v)
            weights = np.stack(
                ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v), axis=-1
            )
            p = np.einsum("...hwk,...kd->...hwd", weights, xyz[vs])
            new = p.size // 3
            grid[:, 1:-1, 1:-1] = np.arange(off, off + new).reshape(p.shape[:-1])
            off += new
            pieces.append(p.reshape(-1, 3))
            seeds.append(np.repeat(vs, (w - 1) * (h - 1), axis=0))
        quads.append(
            np.stack(
                (
                    grid[:, :-1, :-1],
                    grid[:, :-1, 1:],
                    grid[:, 1:, 1:],
                    grid[:, 1:, :-1],
                ),
                axis=-1,
            ).reshape(-1, 4)
        )
    grid = (
        np.concatenate(pieces),
        np.concatenate(quads),
        np.concatenate(seeds),
        np.asarray(rail_pairs, dtype=np.int32).reshape(-1, 2),
        np.asarray(outline_pairs, dtype=np.int32).reshape(-1, 2),
    )
    return grid if face_values is None else (*grid, np.concatenate(child_values))


def fit_guides(xyz, cells, edges, artist, lines):
    if not artist.any():
        return xyz
    # Fit rail vertices to nearby guide segments before inserting the collar.
    tree = KDTree(len(lines))
    for i, (a, b, _) in enumerate(lines):
        tree.insert((a + b) * 0.5, i)
    tree.balance()
    trial = xyz.copy()
    for vertex in np.unique(edges[artist]):
        p = xyz[vertex]
        hits = []
        for _, i, _ in tree.find_n(p, min(8, len(lines))):
            a, b, w = lines[i]
            a, b = np.asarray(a), np.asarray(b)
            d = b - a
            t = np.clip((p - a) @ d / max(float(d @ d), 1e-20), 0, 1)
            displacement = a + t * d - p
            hits.append((displacement @ displacement, i, displacement * w))
        trial[vertex] += min(hits, key=lambda h: h[0])[2]
    return bounded_move(xyz, trial, cells)


def space_cage_corners(xyz, cells, ids, counts, pinned):
    """Give a pinched row space inside its existing cage before subdivision."""
    pieces = counts[ids]
    p = xyz[cells]
    sides = np.roll(p, -1, axis=1) - p
    lengths = np.linalg.norm(sides, axis=2)
    reference = unit(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
    angles = (np.cross(np.roll(sides, 1, axis=1), sides) * reference[:, None]).sum(
        axis=2
    )
    angles /= np.maximum(lengths * np.roll(lengths, 1, axis=1), 1e-30)
    # Keep initially good corners open; a thin but valid fan may need to
    # slide along its length before it can be sampled without a tiny edge.
    floor = np.minimum(0.25, 0.65 * angles.min(axis=1)).clip(min=1e-7)
    spacing = lengths / pieces
    quality = spacing.min(axis=1) / np.maximum(spacing.max(axis=1), 1e-30)
    limit = 1 / 20
    if not (quality < limit).any():
        return xyz
    degree = np.bincount(cells.ravel(), minlength=len(xyz))
    order = np.argsort(cells.ravel(), kind="stable")
    start = np.r_[0, np.cumsum(degree)]
    rng = np.random.default_rng(617)
    for _ in range(16):
        active = np.unique(cells[quality < limit])
        active = active[~pinned[active]]
        if not len(active):
            break
        # Process only disjoint vertex fans in the same batch.
        priority = np.zeros(len(xyz))
        priority[active] = rng.random(len(active)) + 1
        maximum = np.zeros(len(xyz))
        np.maximum.at(maximum, cells.ravel(), np.repeat(priority[cells].max(axis=1), 4))
        vs = active[priority[active] == maximum[active]]
        offsets = np.r_[0, np.cumsum(degree[vs])]
        owner = np.repeat(np.arange(len(vs)), degree[vs])
        corners = order[start[vs[owner]] + np.arange(len(owner)) - offsets[owner]]
        faces, k = np.divmod(corners, 4)
        best = np.minimum.reduceat(quality[faces], offsets[:-1])
        points = xyz[vs].copy()
        ring = xyz[cells[faces]]
        # Each incident edge supplies a direction that remains meaningful
        # even when the fan is almost collinear. These are cage coordinates;
        # the completed grid is fitted with the connected triangle walk.
        neighbor = cells[faces, (k + 1) % 4]
        # Bound the work even at a high-valence pole.
        for j in range(min(8, degree[vs].max())):
            sample = j * np.maximum(8, degree[vs]) // 8
            candidates = offsets[:-1] + np.minimum(sample, degree[vs] - 1)
            direction = xyz[neighbor[candidates]] - points
            for fraction in (0.18, 0.42):
                trial = points + fraction * direction
                ring[np.arange(len(faces)), k] = trial[owner]
                delta = np.roll(ring, -1, axis=1) - ring
                length = np.linalg.norm(delta, axis=2)
                turns = np.cross(np.roll(delta, 1, axis=1), delta)
                sine = (turns * reference[faces, None]).sum(axis=2) / np.maximum(
                    length * np.roll(length, 1, axis=1), 1e-30
                )
                valid = (sine.min(axis=1) >= floor[faces]) & (
                    (turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) > 0
                ).all(axis=1)
                step = length / pieces[faces]
                ratio = step.min(axis=1) / np.maximum(step.max(axis=1), 1e-30)
                # Healthy neighboring cells must stay above the intervention threshold.
                ratio[~valid | (ratio < np.minimum(quality[faces], limit) * 0.95)] = -1
                score = np.minimum.reduceat(ratio, offsets[:-1])
                win = (j < degree[vs]) & (score > best + 1e-6)
                best[win] = score[win]
                xyz[vs[win]] = trial[win]
        sides = np.roll(xyz[cells[faces]], -1, axis=1) - xyz[cells[faces]]
        spacing = np.linalg.norm(sides, axis=2) / pieces[faces]
        quality[faces] = spacing.min(axis=1) / np.maximum(spacing.max(axis=1), 1e-30)
    return xyz


def layout(cage, target, lines, sharp, tracker, seeds, *, check_density=False):
    xyz = values(cage.vertices, "co", np.float32, 3).astype(float)
    cells = values(cage.loops, "vertex_index", np.int32).reshape(-1, 4)
    edges, ids = edge_table(cells)
    rails, artist = feature_rails(xyz, cells, edges, ids, lines, sharp)
    contour = cage.attributes.get(".b_remesh_outline")
    outline_keys = np.empty(0, dtype=np.uint64)
    if contour is not None:
        marked = values(contour.data, "value", np.bool_)
        ends = values(cage.edges, "vertices", np.int32, 2)[marked]
        outline_keys = edge_keys(*ends.T)
        outlines = np.isin(edge_keys(*edges.T), outline_keys)
        rails |= outlines
    if not lines:
        xyz, seeds = relax(
            xyz.astype(np.float32), cells, edges[rails], tracker, seeds, 5
        )
    from .poles import turning_guides
    if contour is not None or (artist.any() and turning_guides(lines)):
        from .contours import align_panels

        artist_keys = edge_keys(*edges[artist].T)
        directions = outlines | artist if contour is not None else artist
        xyz, cells, edges, ids, _, rails, seeds = align_panels(
            xyz, cells.copy(), edges, ids, directions, rails, tracker, seeds
        )
        new_keys = edge_keys(*edges.T)
        artist = np.isin(new_keys, artist_keys)
    if contour is not None:
        from .contours import opposing_rows

        outlines = np.isin(new_keys, outline_keys)
        desired, active = opposing_rows(xyz, cells, ids, outlines, rails, target)
    xyz = fit_guides(xyz, cells, edges, artist, lines)
    keys = edge_keys(edges[rails, 0], edges[rails, 1])
    xyz, cells, owners, collars = collar_cycles(
        xyz,
        cells,
        edges,
        ids,
        outlines if contour is not None else rails,
        open_paths=contour is not None,
    )
    if collars:
        edges, ids = edge_table(cells)
    counts = intervals(xyz, cells, edges, ids, target, rebalance=contour is not None, check_density=check_density)
    if contour is not None and active.any():
        # Changing a single collar can change a shared interval count along
        # an entire strip. Fit the outer rails after allocating the grid.
        movable = np.flatnonzero(active)
        fitted, _ = tracker.walk(desired[movable], seeds[movable])
        original_fit, _ = tracker.walk(xyz[movable], seeds[movable])
        trial = xyz.copy()
        trial[movable] += fitted - original_fit
        affected = cells[active[owners[cells]].any(axis=1)]
        xyz = bounded_move(xyz, trial, affected, preserve_shape=True)
        print(
            f"B-remesh fitted {len(movable):,} automatic outer-rail controls",
            flush=True,
        )
    print(
        f"B-remesh patch grid: {len(cells):,} patches, {rails.sum():,} rail edges "
        f"({artist.sum():,} guided), {collars:,} collar quads; intervals {counts.min()}–{counts.max()}",
        flush=True,
    )
    if contour is not None:
        pinned = np.zeros(len(xyz), bool)
        pinned[
            edges[np.isin(edge_keys(*edges.T), keys) | (np.bincount(ids.ravel()) != 2)]
        ] = True
        xyz = space_cage_corners(xyz, cells, ids, counts, pinned)
    _, anchors = tracker.walk(xyz, seeds[owners])
    return (
        anchors,
        owners,
        tessellate(xyz, cells, edges, ids, counts, keys, outline_keys),
    )


def bounded_move(old, trial, cells, *, preserve_shape=False):
    """Accept local displacements only while all four corners stay oriented."""

    def turns(points):
        edges = np.roll(points, -1, axis=1) - points
        return np.cross(np.roll(edges, 1, axis=1), edges)

    normal = turns(old[cells]).sum(axis=1)

    def quality(points, corner_turns):
        lengths = np.linalg.norm(np.roll(points, -1, axis=1) - points, axis=2)
        sine = (corner_turns * reference[:, None]).sum(axis=2) / np.maximum(
            lengths * np.roll(lengths, 1, axis=1), 1e-30
        )
        return np.minimum(
            sine.min(axis=1),
            lengths.min(axis=1) / np.maximum(lengths.max(axis=1), 1e-30),
        )

    if preserve_shape:
        reference = unit(normal)
        floor = np.minimum(0.35, 0.95 * quality(old[cells], turns(old[cells])))
    for attempt in range(20):
        moved = turns(trial[cells])
        bad = ((moved * normal[:, None]).sum(axis=2) <= 0).any(axis=1)
        bad |= ((moved * moved.sum(axis=1, keepdims=True)).sum(axis=2) <= 0).any(axis=1)
        if preserve_shape:
            bad |= quality(trial[cells], moved) < floor
        bad &= (old[cells] != trial[cells]).any(axis=(1, 2))
        if not bad.any():
            return trial
        ids = np.unique(cells[bad])
        if attempt < 5:
            trial[ids] = (trial[ids] + old[ids]) * 0.5
        else:
            trial[ids] = old[ids]
    return old.copy()


def relax(xyz, cells, rails, tracker, triangles, iterations, *, fixed_vertices=()):
    edges, edge_ids = edge_table(cells)
    pinned = np.zeros(len(xyz), bool)
    pinned[edges[np.bincount(edge_ids.ravel()) != 2]] = True
    pinned[rails] = True
    u, v = rails.T
    rail_degree = np.bincount(rails.ravel(), minlength=len(xyz))
    along = np.concatenate((u, v))
    towards = np.concatenate((v, u))[np.argsort(along, kind="stable")]
    offsets = np.r_[0, np.cumsum(rail_degree)]
    slides = np.flatnonzero(
        (rail_degree == 2)
        & ~np.isin(np.arange(len(xyz)), edges[np.bincount(edge_ids.ravel()) != 2])
    )
    slides = slides[~np.isin(slides,fixed_vertices)] if len(fixed_vertices) else slides
    adjacent = towards[offsets[slides, None] + np.arange(2)]
    corner_count = np.bincount(cells.ravel(), minlength=len(xyz)).clip(1)
    for _ in range(iterations):
        # Each corner fits a square in its local tangent plane. Averaging
        # incident proposals redistributes long and short edges together.
        corners = xyz[cells]
        normal = unit(
            np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
        )
        diagonal = np.roll(corners, -1, axis=1) - np.roll(corners, 1, axis=1)
        square = corners.mean(axis=1, keepdims=True) + 0.5 * np.cross(
            diagonal, normal[:, None, :]
        )
        means = (
            np.column_stack(
                [
                    np.bincount(cells.ravel(), square[:, :, j].ravel(), len(xyz))
                    for j in range(3)
                ]
            )
            / corner_count[:, None]
        )
        desired = np.where(pinned[:, None], xyz, 0.38 * xyz + 0.62 * means)
        # Space samples along straight rail segments, keeping corners and
        # branches anchored. Restrict displacement to the longer segment.
        delta = xyz[adjacent] - xyz[slides, None]
        lengths = np.linalg.norm(delta, axis=2)
        straight = (unit(delta)[:, 0] * unit(delta)[:, 1]).sum(axis=1) < -0.87
        side = lengths.argmax(axis=1)
        selected = slides[straight]
        desired[selected] += (
            unit(delta)[np.arange(len(slides)), side]
            * (0.38 * np.abs(lengths[:, 0] - lengths[:, 1]))[:, None]
        )[straight]
        fitted, ids = tracker.walk(desired, triangles)
        fixed = pinned.copy()
        fixed[selected] = False
        fitted[fixed] = xyz[fixed]
        xyz = bounded_move(xyz, fitted, cells)
        triangles = ids
    return xyz, triangles


def balance_row_widths(xyz, cells, rails, outlines, tracker, seeds):
    """Grade widths across neighboring quads on the same side of a contour."""
    edges, ids = edge_table(cells)
    uses = np.bincount(ids.ravel())
    keys = edge_keys(*edges.T)
    protected = np.isin(keys, edge_keys(*rails.T)) | (uses != 2)
    pinned = np.zeros(len(xyz), bool)
    pinned[edges[protected]] = True
    frontier = np.isin(keys, edge_keys(*outlines.T))[ids].any(axis=1)
    normal = unit(
        np.cross(
            xyz[cells[:, 2]] - xyz[cells[:, 0]], xyz[cells[:, 3]] - xyz[cells[:, 1]]
        )
    )
    order = np.argsort(ids.ravel(), kind="stable")
    offsets = np.r_[0, np.cumsum(uses)]
    start = offsets[:-1][~protected]
    left, right = order[start], order[start + 1]
    f, g = left // 4, right // 4
    smooth = (normal[f] * normal[g]).sum(axis=1) > 0.94
    left, right, f, g = left[smooth], right[smooth], f[smooth], g[smooth]
    for _ in range(4):
        both = frontier[f] | frontier[g]
        frontier[f[both]] = frontier[g[both]] = True
    use = frontier[f] & frontier[g]
    if not use.any():
        return xyz, seeds
    faces, local = np.unique(np.r_[f[use], g[use]], return_inverse=True)
    f, g = np.split(local, 2)
    left_axis, right_axis = left[use] % 2, right[use] % 2
    patch = cells[faces]
    # Mean row width is quad area divided by the mean length of the two
    # sides along the row. Minimize jumps in log width across shared edges.
    for _ in range(5):
        p = xyz[patch]
        sides = np.roll(p, -1, axis=1) - p
        lengths = np.linalg.norm(sides, axis=2)
        n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
        double_area = np.maximum(np.linalg.norm(n, axis=1), 1e-25)
        span = np.maximum(lengths[:, :2] + lengths[:, 2:], 1e-20)
        log_width = np.log(double_area[:, None] / span)
        jump = log_width[f, left_axis] - log_width[g, right_axis]
        residual = np.sign(jump) * np.maximum(np.abs(jump) - np.log(1.4), 0)
        load = np.zeros_like(span)
        np.add.at(load, (f, left_axis), residual)
        np.add.at(load, (g, right_axis), -residual)
        # Differentiate log(area/span) in each corner's tangent plane.
        area_gradient = (
            np.cross(np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1), unit(n)[:, None])
            / double_area[:, None, None]
        )
        tangent = unit(sides)
        gradient = np.zeros_like(p)
        stiffness = np.zeros(lengths.shape)
        for axis in (0, 1):
            deriv = np.zeros_like(p)
            deriv[:, axis::2] = -tangent[:, axis::2]
            deriv[:, (axis + 1) % 4] = tangent[:, axis]
            deriv[:, (axis + 3) % 4] = tangent[:, axis + 2]
            deriv = area_gradient - deriv / span[:, axis, None, None]
            gradient += deriv * load[:, axis, None, None]
            stiffness += (deriv * deriv).sum(axis=2)
        force = np.zeros_like(xyz)
        np.add.at(force, patch.ravel(), gradient.reshape(-1, 3))
        mass = np.bincount(patch.ravel(), stiffness.ravel(), len(xyz))
        shortest = np.full(len(xyz), np.inf)
        np.minimum.at(
            shortest,
            patch.ravel(),
            np.minimum(lengths, np.roll(lengths, 1, axis=1)).ravel(),
        )
        movable = (mass > 0) & ~pinned & (np.linalg.norm(force, axis=1) > 1e-14)
        if not movable.any():
            break
        step = -force[movable] / mass[movable, None]
        step *= np.minimum(
            0.38,
            0.22 * shortest[movable] / np.maximum(np.linalg.norm(step, axis=1), 1e-30),
        )[:, None]
        trial = xyz.copy()
        fit, _ = tracker.walk(xyz[movable] + step, seeds[movable])
        base_fit, _ = tracker.walk(xyz[movable], seeds[movable])
        trial[movable] += fit - base_fit
        xyz = bounded_move(
            xyz, trial, cells[movable[cells].any(axis=1)], preserve_shape=True
        )
        _, seeds[movable] = tracker.walk(xyz[movable], seeds[movable])
    return xyz, seeds


class CageFitError(ValueError):
    """The sampled cage is too coarse to fit within the source distance limit."""


def refit_patch_neighborhoods(xyz, cells, tracker, triangles, fixed, spacing, distant):
    """Fit near misses together with their incident quads, holding marked rows fixed."""
    if np.isin(distant, fixed).any():
        return False
    active = np.zeros(len(xyz), bool)
    active[distant] = True
    for _ in range(2):
        active[cells[active[cells].any(axis=1)]] = True
    active[fixed] = False
    incident = cells[active[cells].any(axis=1)]
    if not len(incident):
        return False
    vertices, inverse = np.unique(incident, return_inverse=True)
    faces = inverse.reshape(incident.shape)
    edges, edge_ids = edge_table(faces)
    free = active[vertices]
    free[edges[np.bincount(edge_ids.ravel()) == 1]] = False
    if not free.any():
        return False
    old = xyz[vertices]
    points = old.astype(np.float64)
    seeds = triangles[vertices].copy()
    sides = np.roll(points[faces], -1, axis=1) - points[faces]
    turns = np.cross(np.roll(sides, 1, axis=1), sides)
    normal = unit(turns.sum(axis=1))
    area = (turns * normal[:, None]).sum(axis=2)
    lengths = np.linalg.norm(sides, axis=2)
    scale = lengths * np.roll(lengths, 1, axis=1)
    floor = np.clip(0.4 * area, 0.006 * scale, 0.12 * scale)

    for _ in range(24):
        closest, located = tracker.walk(points[free], seeds[free])
        seeds[free] = located
        delta = closest - points[free]
        distance = np.linalg.norm(delta, axis=1)
        points[free] += delta * np.maximum(0, 1 - 0.7 * spacing / distance.clip(1e-30))[:, None]
        # A straight projection can cross the opposite edge of a narrow quad.
        # Share the correction among the free vertices of each pinched corner
        # along the gradients of its signed area.
        for _ in range(28):
            sides = np.roll(points[faces], -1, axis=1) - points[faces]
            turns = np.cross(np.roll(sides, 1, axis=1), sides)
            current = unit(turns.sum(axis=1))
            original_side = (turns * normal[:, None]).sum(axis=2)
            current_side = (turns * current[:, None]).sum(axis=2)
            deficit = floor - np.minimum(original_side, current_side)
            face, corner = np.nonzero(deficit > 0)
            if not len(face):
                break
            prev = faces[face, (corner - 1) % 4]
            pivot = faces[face, corner]
            nxt = faces[face, (corner + 1) % 4]
            direction = np.where((original_side[face, corner] < current_side[face, corner])[:, None],
                                 normal[face], current[face])
            gprev = np.cross(direction, points[nxt] - points[pivot])
            gnext = np.cross(direction, points[pivot] - points[prev])
            corners = np.column_stack((prev, pivot, nxt))
            gradient = np.stack((gprev, -gprev - gnext, gnext), axis=1) * free[corners, None]
            step = deficit[face, corner] / (gradient**2).sum(axis=(1, 2)).clip(1e-30)
            shift = np.zeros_like(points)
            np.add.at(shift, corners, gradient * step[:, None, None])
            count = np.bincount(corners.ravel(), minlength=len(points)).clip(1)
            points += 0.9 * shift / count[:, None]

        trial = bounded_move(old, points.astype(np.float32), faces)
        closest, located = tracker.walk(trial, seeds)
        if (np.linalg.norm(trial - closest, axis=1).max() <= 0.75 * spacing
                and np.linalg.norm(trial - old, axis=1).max() <= spacing):
            xyz[vertices], triangles[vertices] = trial, located
            return True
    return False


def generate(
    cage,
    mesh,
    library,
    tree,
    face_shells,
    spacing,
    target,
    lines,
    sharp,
    *,
    mirror_axis=None,
    alternate_cage=None,
    check_density=False,
    region_rows=False,
):
    from .surface import indexed_mesh, indexed_topology, match_shells, source_sampler, anchored_shells
    from .tracking import SourceTriangles

    from . import marked

    tracker = SourceTriangles(mesh, library, face_shells)
    protected = None

    def plan(candidate):
        nonlocal protected
        matches = None
        if face_shells is not None:
            component = indexed_topology(candidate, library)[1]
            matches = anchored_shells(candidate, component)
            if matches is None:
                hits = [tree.find_nearest(v.co) for v in candidate.vertices]
                matches = match_shells(face_shells, component, hits)
        coarse_hit = source_sampler(tree, face_shells, matches, spacing * 4)
        coarse = values(candidate.vertices, "co", np.float32, 3)
        seeds = tracker.locate(coarse, coarse_hit)
        if candidate.attributes.get(marked.LAYER) is not None:
            grid, protected, owners = marked.plan(candidate, target, lines, sharp, region_rows)
            seeds = seeds[owners]
        else:
            seeds, owners, grid = layout(candidate, target, lines, sharp, tracker, seeds, check_density=check_density)
        xyz, cells, parents, _, _ = grid
        if matches is not None and np.any(np.ptp(matches[owners[parents]], axis=1)):
            raise ValueError("A patch spans distinct input shells.")
        return seeds, grid

    def stretch(grid):
        xyz, cells = grid[:2]
        pts = xyz[cells]
        length = np.linalg.norm(np.roll(pts, -1, axis=1) - pts, axis=2)
        return np.percentile(
            length.max(axis=1) / np.maximum(length.min(axis=1), 1e-30), [95, 99]
        )

    seeds, grid = plan(cage)
    if alternate_cage and cage.get("b_remesh_split_long_edges"):
        score = stretch(grid)
        # Subdivision can join a long chain of constrained opposite edges.
        # Compare the original topology when row counts stretch many quads.
        if score[0] > 8 or score[1] > 20:
            import bpy

            alternate = alternate_cage()
            try:
                alt_seeds, alt_grid = plan(alternate)
                other = stretch(alt_grid)
                if (
                    abs(len(alt_grid[1]) - target) <= max(1, 0.025 * target)
                    and other[0] * other[1] < score[0] * score[1]
                ):
                    seeds, grid = alt_seeds, alt_grid
                print(
                    f"B-remesh predicted strip stretch p95/p99: split {score}, original {other}",
                    flush=True,
                )
            except (ValueError, RuntimeError) as exc:
                print(f"B-remesh alternate cage declined: {exc}", flush=True)
            finally:
                bpy.data.meshes.remove(alternate)
    xyz, cells, parents, rails, outlines = grid
    fixed = np.unique(protected[0]) if protected is not None else ()
    projected, triangles = tracker.walk(xyz, seeds[parents])
    if len(fixed):
        projected[fixed] = xyz[fixed]
    if mirror_axis is not None:
        boundary_edges, face_edges = edge_table(cells)
        rim = np.unique(boundary_edges[np.bincount(face_edges.ravel()) == 1])
        xyz[rim, mirror_axis] = 0
        projected[rim, mirror_axis] = 0
    xyz = bounded_move(xyz.astype(np.float32), projected.copy(), cells)
    iterations = 32 if region_rows else (8 if not lines else 5)
    xyz, triangles = relax(xyz, cells, rails, tracker, triangles, iterations, fixed_vertices=fixed)
    if len(outlines):
        from .contours import fit_panel_rows

        guides = np.vstack((outlines, protected[0])) if protected is not None else outlines
        xyz, triangles = fit_panel_rows(xyz, cells, rails, guides, tracker, triangles, spacing)
    closest, triangles = tracker.walk(xyz, triangles)
    error = np.linalg.norm(closest - xyz, axis=1)
    # A triangle walk stops at an unpaired import edge. Reacquire only distant
    # samples, on the same source shell, and keep the closer valid triangle.
    distant = np.flatnonzero(error > 0.75 * spacing)
    if len(distant):
        expected = face_shells[tracker.polygons[triangles[distant]]] if face_shells is not None else None
        sample = source_sampler(tree, face_shells, expected, spacing * 4)
        new_ids = tracker.locate(xyz[distant], sample)
        fit, new_ids = tracker.walk(xyz[distant], new_ids)
        closer = np.linalg.norm(fit - xyz[distant], axis=1) < error[distant]
        use = distant[closer]
        closest[use], triangles[use] = fit[closer], new_ids[closer]
        trial = xyz.copy()
        trial[distant] = closest[distant]
        if len(fixed):
            trial[fixed] = xyz[fixed]
        if mirror_axis is not None:
            trial[rim, mirror_axis] = 0
        xyz = bounded_move(xyz, trial, cells)
        error = np.linalg.norm(closest - xyz, axis=1)
    if error.max() > 0.75 * spacing:
        missed = np.flatnonzero(error > 0.75 * spacing)
        if (protected is None or mirror_axis is not None or error.max() > 1.5 * spacing
                or not refit_patch_neighborhoods(xyz, cells, tracker, triangles, fixed, spacing, missed)):
            raise CageFitError(
                f"A patch vertex is {error.max() / spacing:.2f} target edge lengths from its source sheet."
            )
    result = indexed_mesh("Source-tracked patch grid", xyz, cells)
    try:
        if protected is not None:
            marked.write_labels(result,*protected)
        pairs = values(result.edges, "vertices", np.int32, 2)
        layer = result.attributes.new("b_remesh_feature_rail", "BOOLEAN", "EDGE")
        layer.data.foreach_set(
            "value", np.isin(edge_keys(*pairs.T), edge_keys(*rails.T))
        )
        if len(outlines):
            outline_layer = result.attributes.new("b_remesh_contour", "BOOLEAN", "EDGE")
            outline_layer.data.foreach_set(
                "value", np.isin(edge_keys(*pairs.T), edge_keys(*outlines.T))
            )
        layer = result.attributes.new("b_remesh_source_triangle", "INT", "POINT")
        layer.data.foreach_set("value", triangles)
        return result, tracker, triangles
    except Exception:
        import bpy

        bpy.data.meshes.remove(result)
        raise


def improve_stretched(
    mesh, tracker, triangles, *, fixed_boundary=False, mirror_axis=None
):
    """Redistribute vertices in stretched one-rings, preserving rails and corner signs."""
    xyz = values(mesh.vertices, "co", np.float32, 3)
    cells = values(mesh.loops, "vertex_index", np.int32).reshape(-1, 4)
    edges = values(mesh.edges, "vertices", np.int32, 2)
    edge_ids = values(mesh.loops, "edge_index", np.int32).reshape(-1, 4)
    uses = np.bincount(edge_ids.ravel(), minlength=len(edges))
    if mirror_axis is None:
        rail = values(mesh.attributes["b_remesh_feature_rail"].data, "value", np.bool_)
    else:
        from .marked import LAYER

        attr = mesh.attributes.get(LAYER)
        rail = (
            values(attr.data, "value", np.int32) > 0
            if attr
            else np.zeros(len(edges), bool)
        )
        face_normals = values(mesh.polygons, "normal", np.float32, 3)
        total = np.zeros((len(edges), 3))
        np.add.at(total, edge_ids.ravel(), np.repeat(face_normals, 4, axis=0))
        rail |= (uses == 2) & (
            np.linalg.norm(total, axis=1) < 2 * np.cos(np.deg2rad(20))
        )
    rails = edges[rail | (uses != 2)]
    # Around straight rail points only the longitudinal coordinate is free.
    starts, ends = rails.ravel(), rails[:, ::-1].ravel()
    rail_degree = np.bincount(starts, minlength=len(xyz))
    rail_ends = ends[np.argsort(starts, kind="stable")]
    slides = np.flatnonzero(rail_degree == 2)
    offsets = np.r_[0, np.cumsum(rail_degree)]
    adjacent = rail_ends[offsets[slides, None] + np.arange(2)]
    sides = unit(xyz[adjacent] - xyz[slides, None])
    straight = (sides[:, 0] * sides[:, 1]).sum(axis=1) < -0.82
    free = rail_degree == 0
    free[slides[straight]] = True
    if fixed_boundary:
        free[edges[uses != 2]] = False
    if mirror_axis is not None:
        boundary = np.zeros(len(xyz), bool)
        boundary[edges[uses == 1]] = True
        band = boundary.copy()
        for _ in range(2):
            band[cells[band[cells].any(axis=1)]] = True
        free &= band
        free[rails] = False
        sliding = slides[straight & boundary[slides]]
        free[sliding] = True
        free[edges[rail]] = False
        # Reserve disjoint intervals on the original cut. A seam sample can
        # improve spacing without passing a neighbor or rounding a corner.
        reference = xyz.copy()
        segments = np.zeros((len(xyz), 2, 3), np.float32)
        segments[slides] = xyz[adjacent] - xyz[slides, None]
        selected_side = np.sign(
            xyz[np.argmax(np.abs(xyz[:, mirror_axis])), mirror_axis]
        )
    tangent = np.zeros_like(xyz)
    tangent[slides] = unit(sides[:, 1] - sides[:, 0])
    corner_ids = np.argsort(cells.ravel(), kind="stable")
    n = np.bincount(cells.ravel(), minlength=len(xyz))
    first = np.r_[0, np.cumsum(n)]
    rng = np.random.default_rng(271)

    def shape(points, normals, stretch_only=False):
        edges = np.roll(points, -1, axis=1) - points
        lengths = np.linalg.norm(edges, axis=2)
        turns = np.cross(np.roll(edges, 1, axis=1), edges)
        minimum = np.min(
            (turns * normals[:, None]).sum(axis=2)
            / np.maximum(lengths * np.roll(lengths, 1, axis=1), 1.0e-30),
            axis=1,
        )
        valid = ((turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) > 0).all(axis=1)
        ratio = lengths.min(axis=1) / np.maximum(lengths.max(axis=1), 1.0e-30)
        if stretch_only:
            return np.where(valid & (minimum > 0), ratio, -1.0)
        return np.where(valid, np.minimum(ratio, minimum), -1.0)

    def score(quality, offsets, degrees):
        return (
            np.minimum.reduceat(quality, offsets[:-1])
            + 0.02 * np.add.reduceat(quality, offsets[:-1]) / degrees
        )

    p = xyz[cells]
    normals = unit(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
    base = shape(p, normals)
    has_contours = mesh.attributes.get("b_remesh_contour") is not None
    for iteration in range(64 if has_contours else 32):
        severe = iteration >= 32
        if iteration == 32:
            base = shape(p, normals, stretch_only=True)
        active = np.unique(cells[base < (0.025 if severe else 0.235)])
        active = active[free[active]]
        if not len(active):
            break
        # The selected vertices have disjoint face fans, so accepted local
        # improvements cannot invalidate one another.
        priority = np.zeros(len(xyz))
        priority[active] = rng.random(len(active)) + 1
        highest = priority[cells].max(axis=1)
        neighborhood = np.zeros(len(xyz))
        np.maximum.at(neighborhood, cells.ravel(), np.repeat(highest, 4))
        vs = active[priority[active] == neighborhood[active]]
        offsets = np.r_[0, np.cumsum(n[vs])]
        owner = np.repeat(np.arange(len(vs)), n[vs])
        indices = corner_ids[first[vs[owner]] + np.arange(len(owner)) - offsets[owner]]
        face, corner = indices // 4, indices % 4
        src = xyz[vs]
        deltas = p[face, (corner + 1) % 4] - src[owner]
        lengths = np.linalg.norm(deltas, axis=1)
        shortest = np.minimum.reduceat(lengths, offsets[:-1])
        longest = np.maximum.reduceat(lengths, offsets[:-1])
        short = np.where((lengths == shortest[owner])[:, None], deltas, 0)
        long = np.where((lengths == longest[owner])[:, None], deltas, 0)
        repel = -unit(np.add.reduceat(short, offsets[:-1]))
        attract = unit(np.add.reduceat(long, offsets[:-1]))
        mean = np.add.reduceat(deltas, offsets[:-1]) / n[vs, None]
        size = np.add.reduceat(lengths, offsets[:-1]) / n[vs]

        best = (
            np.minimum.reduceat(base[face], offsets[:-1])
            if severe
            else score(base[face], offsets, n[vs])
        )
        trial = p[face].copy()
        steps = [
            repel * 0.24,
            attract * 0.22,
            (repel + attract) * 0.08,
            unit(mean) * 0.12,
        ]
        if severe:
            # A normal-sized relaxation step can cross an entire thin fan.
            # Search both tangent axes with small steps as well as full steps.
            normal = unit(np.add.reduceat(normals[face], offsets[:-1]))
            lateral = unit(np.cross(normal, attract))
            along = unit(np.cross(lateral, normal))
            steps.extend(
                direction * scale
                for direction in (along, -along, lateral, -lateral)
                for scale in (0.015, 0.06, 0.20)
            )
        for direction in steps:
            step = direction * size[:, None]
            on_rail = rail_degree[vs] > 0
            step[on_rail] = (step[on_rail] * tangent[vs[on_rail]]).sum(axis=1)[
                :, None
            ] * tangent[vs[on_rail]]
            fit, ids = tracker.walk(src + step, triangles[vs])
            if mirror_axis is not None and np.any(boundary[vs]):
                on_cut = boundary[vs]
                cut_ids = vs[on_cut]
                delta = segments[cut_ids]
                goal = src[on_cut] + step[on_cut] - reference[cut_ids]
                t = np.clip(
                    np.einsum("ij,ikj->ik", goal, delta)
                    / np.maximum((delta**2).sum(axis=2), 1e-30),
                    0,
                    0.48,
                )
                offsets_on_cut = t[:, :, None] * delta
                nearest = np.linalg.norm(offsets_on_cut - goal[:, None], axis=2).argmin(
                    axis=1
                )
                fit[on_cut] = (
                    reference[cut_ids]
                    + offsets_on_cut[np.arange(len(cut_ids)), nearest]
                )
                ids[on_cut] = triangles[cut_ids]
            trial[np.arange(len(face)), corner] = fit[owner]
            quality = shape(trial, normals[face], severe)
            scores = (
                np.minimum.reduceat(quality, offsets[:-1])
                if severe
                else score(quality, offsets, n[vs])
            )
            accept = (scores > best + 1e-5) & (
                np.minimum.reduceat(quality, offsets[:-1]) > 0
            )
            if mirror_axis is not None:
                accept &= boundary[vs] | (fit[:, mirror_axis] * selected_side > 0)
            best[accept] = scores[accept]
            xyz[vs[accept]] = fit[accept]
            triangles[vs[accept]] = ids[accept]
        p[face] = xyz[cells[face]]
        moved = p[face]
        normals[face] = unit(
            np.cross(moved[:, 2] - moved[:, 0], moved[:, 3] - moved[:, 1])
        )
        base[face] = shape(moved, normals[face], severe)
    if has_contours:
        marked = values(mesh.attributes["b_remesh_contour"].data, "value", np.bool_)
        xyz, triangles = balance_row_widths(
            xyz, cells, rails, edges[marked], tracker, triangles
        )
    mesh.vertices.foreach_set("co", xyz.ravel())
    mesh.update()
    if mirror_axis is None:
        mesh.attributes["b_remesh_source_triangle"].data.foreach_set("value", triangles)
