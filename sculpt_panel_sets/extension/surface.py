"""Mesh measurements and connected components for sculpt Face Sets."""

import numpy as np


def read(collection, name, width=1, dtype=np.float32):
    values = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(name, values)
    return values.reshape(-1, width) if width > 1 else values


def face_sets(mesh):
    attr = mesh.attributes.get(".sculpt_face_set")
    return read(attr.data, "value", dtype=np.int32) if attr else np.ones(len(mesh.polygons), np.int32)


def components(count, first, second):
    """Parallel minimum-label union with path compression, including isolated faces."""
    parent = np.arange(count, dtype=np.int32)
    while len(first):
        a, b = parent[first], parent[second]
        different = a != b
        if not different.any():
            break
        a, b = a[different], b[different]
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while True:
            shortened = parent[parent]
            if np.array_equal(shortened, parent):
                break
            parent = shortened
        first, second = first[different], second[different]
    return parent


def grow_labels(labels, a, b, missing):
    """Assign each reachable face the label of a nearest seed in edge hops."""
    while True:
        to_a = (labels[a] == missing) & (labels[b] != missing)
        to_b = (labels[b] == missing) & (labels[a] != missing)
        if not (to_a.any() or to_b.any()):
            return
        np.minimum.at(labels, a[to_a], labels[b[to_a]])
        np.minimum.at(labels, b[to_b], labels[a[to_b]])


def secondary_normal_spread(normals, diffuse):
    """RMS angular variation along the less curved local tangent direction."""
    mean = np.column_stack([diffuse(column) for column in normals.T])
    mean /= np.maximum(np.linalg.norm(mean, axis=1)[:, None], 1e-15)
    ref = np.zeros_like(mean)
    ref[:, 2] = 1
    ref[np.abs(mean[:, 2]) > .85] = (0, 1, 0)
    u = np.cross(ref, mean)
    u /= np.maximum(np.linalg.norm(u, axis=1)[:, None], 1e-15)
    v = np.cross(mean, u)
    # Project the second moments into the tangent plane of the mean normal.
    # The projected mean is zero, so these are also its central moments.
    uu, vv, uv = np.zeros((3, len(normals)), dtype=np.float32)
    for i in range(3):
        for j in range(i, 3):
            moment = diffuse(normals[:, i] * normals[:, j])
            factor = 1 if i == j else 2
            uu += factor * moment * u[:, i] * u[:, j]
            vv += factor * moment * v[:, i] * v[:, j]
            uv += moment * u[:, i] * v[:, j]
            if i != j:
                uv += moment * u[:, j] * v[:, i]
    minor = .5 * (uu + vv - np.hypot(uu - vv, 2*uv))
    return np.sqrt(np.maximum(minor, 0))


class Surface:
    def __init__(self, obj, respect_sets):
        self.respect_sets = respect_sets
        mesh = obj.data
        self.count = len(mesh.polygons)
        if not self.count:
            raise ValueError("The mesh has no faces")
        linear = np.asarray(obj.matrix_world.to_3x3(), dtype=np.float64)
        determinant = np.linalg.det(linear)
        if abs(determinant) < 1e-20:
            raise ValueError("The object transform collapses an axis")
        self.xyz = read(mesh.vertices, "co", 3)
        world = (self.xyz @ linear.T).astype(np.float32)
        self.default_width = max(float(np.linalg.norm(np.ptp(world, axis=0))) * .02, 1e-12)
        self.hidden = read(mesh.polygons, "hide", dtype=np.bool_)
        normals = (read(mesh.polygons, "normal", 3) @ np.linalg.inv(linear)).astype(np.float32)
        lengths = np.linalg.norm(normals, axis=1)
        area = read(mesh.polygons, "area") * (abs(determinant) * lengths)
        normals /= np.maximum(lengths[:, None], 1e-30)
        self.normals = normals

        sizes = read(mesh.polygons, "loop_total", dtype=np.int32)
        owners = np.repeat(np.arange(self.count, dtype=np.int32), sizes)
        loop_edges = read(mesh.loops, "edge_index", dtype=np.int32)
        loop_verts = read(mesh.loops, "vertex_index", dtype=np.int32)
        # Exactly two opposing corners are needed for a signed manifold hinge.
        order = np.argsort(loop_edges, kind="stable")
        uses = np.bincount(loop_edges, minlength=len(mesh.edges))
        edge_ids = np.flatnonzero(uses == 2)
        offsets = np.cumsum(uses)[edge_ids] - 2
        i, j = order[offsets], order[offsets + 1]
        a, b = owners[i], owners[j]
        keep = (~self.hidden[a] & ~self.hidden[b] & (area[a] > 0) & (area[b] > 0)
                & (loop_verts[i] != loop_verts[j]) & (a != b))
        if respect_sets:
            labels = face_sets(mesh)
            keep &= labels[a] == labels[b]
        sharp = mesh.attributes.get("sharp_edge")
        if sharp:
            keep &= ~read(sharp.data, "value", dtype=np.bool_)[edge_ids]
        a, b, i, j = a[keep], b[keep], i[keep], j[keep]
        edge = world[loop_verts[j]] - world[loop_verts[i]]
        edge_length = np.linalg.norm(edge, axis=1)
        tangent = edge / np.maximum(edge_length[:, None], 1e-30)
        sine = np.einsum("ij,ij->i", np.cross(normals[a], normals[b]), tangent)
        cosine = np.einsum("ij,ij->i", normals[a], normals[b])
        turn = np.arctan2(sine * np.sign(determinant), cosine)
        # A sharp crease is a boundary. Its incident faces can both be flat.
        smooth = (np.abs(turn) < np.deg2rad(40)) & (edge_length > 0)
        self.a, self.b = a[smooth], b[smooth]
        edge_length = edge_length[smooth]
        self.shared_length = edge_length
        integral = turn[smooth] * edge_length
        total = self.sum_neighbors(integral, integral)
        self.curvature = (total / np.maximum(2 * area, 1e-30)).astype(np.float32)
        # The directional part of the normal cycle distinguishes the shoulder of
        # a cylindrical strip from a corner that turns about two axes.
        # Accumulate in one coordinate frame so filtering precedes eigenanalysis.
        # This lets opposite remeshing errors cancel before measuring roundness.
        hinge = tangent[smooth]
        self.tensor = []
        for axis, other in ((0,0), (1,1), (0,1), (0,2), (1,2)):
            contribution = integral * hinge[:, axis] * hinge[:, other]
            self.tensor.append((self.sum_neighbors(contribution, contribution)
                                / np.maximum(2 * area, 1e-30)).astype(np.float32))
        centers = (read(mesh.polygons, "center", 3) @ linear.T).astype(np.float32)
        distance = np.linalg.norm(centers[self.a] - centers[self.b], axis=1)
        self.spacing = float(np.median(distance)) if len(distance) else self.default_width
        # Flux across an edge scales with shared edge length / dual-edge length.
        self.weight = edge_length / np.maximum(distance, max(self.spacing * 1e-5, 1e-30))
        self.weight_sum = self.sum_neighbors(self.weight, self.weight)
        self.area = area
        self._width = None

    def sum_neighbors(self, to_a, to_b):
        return (np.bincount(self.a, weights=to_a, minlength=self.count)
                + np.bincount(self.b, weights=to_b, minlength=self.count))

    def measured_turn(self, width):
        if self._width == width:
            return self._turn
        # Diffuse the signed measurement over a fraction of the requested width.
        # Limit passes on very dense meshes so preview work stays bounded.
        variance = (width * .18) ** 2
        passes = min(24, max(1, int(np.ceil(min(24., variance / max(self.spacing**2, 1e-30) * 4)))))
        blend = np.minimum(.8, variance / (2 * passes) * self.weight_sum / np.maximum(self.area, 1e-30))
        denominator = np.maximum(self.weight_sum, 1e-30)
        def diffuse(value):
            if not value.any():
                return value
            for _ in range(passes):
                neighbors = self.sum_neighbors(self.weight * value[self.b], self.weight * value[self.a])
                mean = neighbors / denominator
                value = (value + blend * (mean - value)).astype(np.float32)
            return value
        trace = diffuse(self.curvature)
        xx, yy, xy, xz, yz = map(diffuse, self.tensor)
        zz = trace - xx - yy
        norm2 = xx*xx + yy*yy + zz*zz + 2*(xy*xy + xz*xz + yz*yz)
        spread = np.sqrt(np.maximum(2*norm2 - trace*trace, 0))
        corner = .5 * (np.abs(trace) - spread)
        if width > 4 * self.spacing and np.any(np.abs(corner) * width >= np.deg2rad(.65)):
            # A cylinder's normals lie in a common plane even when its voxel
            # edges zigzag. Confirm a second bend from the spread of observed
            # normals projected into the local tangent plane.
            observed = secondary_normal_spread(self.normals, diffuse) / np.sqrt(variance)
            corner = np.copysign(np.minimum(np.abs(corner), observed), corner)
        self._width, self._turn = width, (np.rad2deg(trace * width), np.rad2deg(corner * width))
        return self._turn

    def segment(self, width, angle, blocked=None):
        width = width or self.default_width
        turn, corner = self.measured_turn(width)
        kind = np.zeros(self.count, np.int8)
        kind[turn >= angle] = 1
        kind[turn <= -angle] = -1
        junction = (np.abs(corner) >= angle * .65) & (np.abs(corner) >= .17 * np.abs(turn))
        if width > 4 * self.spacing and junction.any():
            # A few isolated estimates of a second bend can flicker at a voxel
            # shoulder. Require support over an area relative to the feature scale.
            connected = junction[self.a] & junction[self.b] & ((corner[self.a] < 0) == (corner[self.b] < 0))
            patches = components(self.count, self.a[connected], self.b[connected])
            support = np.bincount(patches[junction], weights=self.area[junction], minlength=self.count)
            junction &= support[patches] >= .05 * width**2
        kind[junction & (corner >= 0)] *= 2
        kind[junction & (corner < 0)] = 3
        allowed = kind[self.a] == kind[self.b]
        if blocked is not None:
            allowed &= ~blocked[self.a] & ~blocked[self.b]
        groups = components(self.count, self.a[allowed], self.b[allowed])
        # Adjacent fillets can touch by one or two faces at a three-way corner.
        # Identify connected strip interiors, then give the shoulders back to
        # their nearest interior. Thin strips without an interior keep their ID.
        strips = np.abs(kind) == 1
        if strips.any():
            if blocked is not None:
                strips &= ~blocked
            core = strips.copy()
            # Erode from actual two-axis corners only. Eroding from every panel
            # shoulder also cuts through narrow, continuous ribbons.
            near_corner = np.abs(kind) >= 2
            if blocked is not None:
                near_corner &= ~blocked
            core[self.a[near_corner[self.b]]] = False
            core[self.b[near_corner[self.a]]] = False
            links = allowed & strips[self.a]
            a, b = self.a[links], self.b[links]
            layers = max(1, min(10, round(width * .12 / max(self.spacing, 1e-30))))
            for _ in range(layers - 1):
                front = core[a] != core[b]
                core[a[front]] = False
                core[b[front]] = False
            interior = core[a] & core[b]
            roots = components(self.count, a[interior], b[interior])
            roots[~core] = self.count
            # Skip the reconstruction for strips whose interior stayed connected.
            low = np.full(self.count, self.count, np.int32)
            high = np.full(self.count, -1, np.int32)
            np.minimum.at(low, groups[core], roots[core])
            np.maximum.at(high, groups[core], roots[core])
            split = high > low
            active = split[groups[a]]
            a, b = a[active], b[active]
            roots[~split[groups]] = self.count
            # Propagate until thin branches are assigned, retaining connectivity.
            grow_labels(roots, a, b, self.count)
            assigned = roots != self.count
            groups[assigned] = roots[assigned]
        groups[self.hidden] = -1
        if blocked is not None:
            groups[blocked] = -1
        if strips.any():
            self.split_at_panel_changes(groups, kind, width)
        return groups, kind

    def split_at_panel_changes(self, groups, kind, width):
        """Separate two bevel runs sharing a wall where their opposite panels change."""
        a, b = self.a, self.b
        forward = (np.abs(kind[a]) == 1) & (kind[b] == 0)
        reverse = (np.abs(kind[b]) == 1) & (kind[a] == 0)
        contact = (forward | reverse) & (groups[a] >= 0) & (groups[b] >= 0)
        if not contact.any():
            return
        strips = np.where(forward[contact], a[contact], b[contact])
        panels = groups[np.where(forward[contact], b[contact], a[contact])]
        pair = groups[strips].astype(np.int64) * self.count + panels
        keys, inverse = np.unique(pair, return_inverse=True)
        lengths = np.bincount(inverse, weights=self.shared_length[contact])
        by_strip = {}
        for key, length in zip(keys.tolist(), lengths.tolist()):
            by_strip.setdefault(key // self.count, []).append((length, key))
        seed_pairs = []
        split_groups = []
        for group, contacts in by_strip.items():
            if len(contacts) < 3:
                continue
            contacts.sort(reverse=True)
            longest, second = contacts[0][0], contacts[1][0]
            # One shared wall spans both runs. Require substantial contact on
            # the opposite shoulders so a small panel at a tip cannot cut a strip.
            opposite = [(length, key) for length, key in contacts[1:]
                        if length >= max(width, .15 * longest)]
            if len(opposite) >= 2 and longest >= 1.4 * second:
                split_groups.append(group)
                seed_pairs.extend(key for _, key in opposite)
        if not split_groups:
            return
        active = np.isin(groups, split_groups)
        link = active[a] & (groups[a] == groups[b])
        a, b = a[link], b[link]
        seed = np.isin(pair, seed_pairs)
        nearest = np.full(self.count, self.count, np.int32)
        np.minimum.at(nearest, strips[seed], panels[seed])
        grow_labels(nearest, a, b, self.count)
        same = nearest[a] == nearest[b]
        roots = components(self.count, a[same], b[same])
        groups[active] = roots[active]
