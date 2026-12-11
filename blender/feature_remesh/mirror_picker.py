"""On-demand viewport handles for selecting a local mirror axis and source side."""

from itertools import product
from math import cos, hypot, pi, sin

import blf
import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

active = None


def handles(region, view, matrix, scale, left, right):
    basis = matrix.to_3x3()
    screen = view.view_rotation.inverted()
    axes = [screen @ col.normalized() for col in basis.col]
    origin = location_3d_to_region_2d(region, view, matrix.translation)
    if origin is None:
        origin = Vector(((left + right) / 2, region.height / 2))
    space = min(origin.x - left, right - origin.x, origin.y, region.height - origin.y)
    length = min(
        115 * scale,
        0.31 * min(right - left, region.height),
        max(45 * scale, space / 1.35),
    )
    radius = min(13 * scale, 0.13 * length)
    # Shrink around the true origin first; bring the picker into view when
    # the pivot is off-screen or hidden behind an overlapping sidebar.
    pad = length + 2 * radius
    origin.x = max(left + pad, min(right - pad, origin.x))
    origin.y = max(pad, min(region.height - pad, origin.y))
    offsets = {}
    # Place well-separated projected axes first. In an axis-aligned view
    # the two depth handles would otherwise coincide at the origin.
    for axis in sorted(range(3), key=lambda i: -axes[i].xy.length):
        offset = axes[axis].xy * length
        if offset.length < 3 * radius or any(
            min((p - offset).length, (p + offset).length) < 3 * radius
            for p in offsets.values()
        ):
            candidates = [
                Vector((cos(a * pi / 12), sin(a * pi / 12))) * (0.65 * length)
                for a in range(24)
            ]

            def score(candidate, desired=offset):
                clearance = min(
                    (
                        min((p - candidate).length, (p + candidate).length)
                        for p in offsets.values()
                    ),
                    default=length,
                )
                return (
                    min(clearance, 3.5 * radius) - 0.25 * (desired - candidate).length
                )

            offset = max(candidates, key=score)
        offsets[axis] = offset
    tips = {
        sign * (i + 1): origin + sign * offsets[i] for i in range(3) for sign in (-1, 1)
    }
    return origin, tips, axes, radius


class Picker:
    def __init__(self, context):
        self.area = context.area
        self.region = context.region
        self.view = context.region_data
        self.obj = context.active_object
        self.scale = context.preferences.system.ui_scale
        self.hover = 0
        self.handler = bpy.types.SpaceView3D.draw_handler_add(
            self.draw, (), "WINDOW", "POST_PIXEL"
        )
        self.area.header_text_set(
            "Mirror — click the side to keep   •   Esc or right-click to cancel"
        )
        self.area.tag_redraw()

    def layout(self):
        left, right = 0, self.region.width
        for r in self.area.regions:
            if r.width <= 1:
                continue
            if r.type == "TOOLS":
                left = max(left, r.x + r.width - self.region.x)
            elif r.type == "UI":
                right = min(right, r.x - self.region.x)
        return handles(
            self.region, self.view, self.obj.matrix_world, self.scale, left, right
        )

    def hit(self, event):
        _, tips, _, radius = self.layout()
        x = event.mouse_x - self.region.x
        y = event.mouse_y - self.region.y
        direction = min(tips, key=lambda d: hypot(tips[d].x - x, tips[d].y - y))
        return (
            direction
            if hypot(tips[direction].x - x, tips[direction].y - y) <= radius * 1.3
            else 0
        )

    def draw(self):
        context = bpy.context
        if (
            context.area != self.area
            or context.region != self.region
            or context.active_object != self.obj
        ):
            return
        origin, tips, axes, radius = self.layout()
        theme = context.preferences.themes[0].user_interface
        colors = [tuple(getattr(theme, "axis_" + axis))[:3] for axis in "xyz"]
        shader = gpu.shader.from_builtin("SMOOTH_COLOR")

        def paint(kind, points, colors):
            shader.bind()
            batch_for_shader(
                shader, kind, {"pos": [(p.x, p.y, 0) for p in points], "color": colors}
            ).draw(shader)

        shafts, shaft_colors = [], []
        for direction, tip in tips.items():
            shafts.extend((origin, tip))
            shaft_colors.extend([(*colors[abs(direction) - 1], 1)] * 2)
        paint("LINES", shafts, shaft_colors)
        # Draw the three visible faces of an object-aligned cube at each tip.
        # Sorting all six faces also handles a negatively scaled object.
        boxes, face_colors = [], []
        for direction, tip in tips.items():
            color = colors[abs(direction) - 1]
            hot = self.hover == direction
            size = radius * (0.80 if hot else 0.65)
            faces = []
            for i, sign in product(range(3), (-1, 1)):
                j, k = (i + 1) % 3, (i + 2) % 3
                corners = [
                    tip + size * (sign * axes[i] + a * axes[j] + b * axes[k]).xy
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
                ]
                faces.append((sign * axes[i].z, i, corners))
            for _, i, corners in sorted(faces, key=lambda f: f[0]):
                shade = (0.70, 0.84, 1.0)[i]
                rgba = (
                    *[min(1.0, c * shade + (0.30 if hot else 0.05)) for c in color],
                    1.0,
                )
                boxes.extend(corners[k] for k in (0, 1, 2, 0, 2, 3))
                face_colors.extend([rgba] * 6)
        paint("TRIS", boxes, face_colors)
        for direction, tip in tips.items():
            label = ("+" if direction > 0 else "−") + "XYZ"[abs(direction) - 1]
            blf.size(0, round(13 * self.scale))
            width, _ = blf.dimensions(0, label)
            blf.position(0, tip.x - width / 2, tip.y + radius + 2, 0)
            blf.color(0, 1, 1, 1, 1)
            blf.draw(0, label)


def begin(context):
    global active
    active = Picker(context)
    return active


@bpy.app.handlers.persistent
def close(*_):
    global active
    if active is None:
        return
    bpy.types.SpaceView3D.draw_handler_remove(active.handler, "WINDOW")
    try:
        active.area.header_text_set(None)
        active.area.tag_redraw()
    except ReferenceError:
        pass  # The user closed the viewport or switched files.
    active = None
