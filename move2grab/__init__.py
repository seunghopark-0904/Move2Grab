# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Seungho
# Move2Grab is free software under the GNU GPL version 3 or any later version.
# Distributed without warranty. See LICENSE for the complete terms.
# 2026-12-25: packaged as move2grab with license notice. Brush code unchanged.

bl_info = {
    "name": "Move2Grab",
    "author": "Seungho",
    "version": (3, 6, 0),
    "blender": (5, 1, 0),
    "location": "View3D > Sidebar > Move2Grab  |  G (nothing selected)",
    "description": "Grab / Grab 2D / Project / Relax brushes for vertex sculpting with per-stroke undo",
    "category": "Mesh",
}

import bpy
import bmesh
import gpu
import blf
import math
import time
from array import array
from gpu_extras.batch import batch_for_shader
from bpy_extras import view3d_utils
from mathutils import Vector


SELECTION_WEIGHT_LAYER = '_move2grab_selection_weight'
_EMPTY_OVERLAY = object()


def _history_size(value):
    """Estimate retained bytes, including nested flags, weights and hide history."""
    from sys import getsizeof
    size = getsizeof(value)
    if isinstance(value, dict):
        size += sum(_history_size(k) + _history_size(v) for k, v in value.items())
    elif isinstance(value, (list, tuple)):
        size += sum(_history_size(v) for v in value)
    elif isinstance(value, Vector):
        size += 12
    return size


class _Positions:
    """Store XYZ and indices at BMesh precision instead of keeping Python vectors."""
    __slots__ = ('indices', 'coords')

    def __init__(self, pairs):
        self.indices = array('I')
        self.coords = array('f')
        for i, co in pairs:
            self.indices.append(i)
            self.coords.extend(co)

    def __iter__(self):
        values = iter(self.coords)
        for idx in self.indices:
            yield idx, Vector((next(values), next(values), next(values)))

    def __sizeof__(self):
        from sys import getsizeof
        return object.__sizeof__(self) + getsizeof(self.indices) + getsizeof(self.coords)


def _visible_neighbors(v):
    for edge in v.link_edges:
        if not edge.hide:
            other = edge.other_vert(v)
            if not other.hide:
                yield other.index


def _grow_blur_selection(bm, old, width):
    """Expand each local peak into its inner shoulder, then feather outwards.

    Read the old mask throughout the growth pass so that a single click cannot
    flood a mesh. No click counter or extra mesh layer is needed after undo.
    """
    result = old.copy()
    front = {}
    for v in bm.verts:
        i = v.index
        strength = old[i]
        if not strength or v.hide:
            continue
        neighbors = list(_visible_neighbors(v))
        # Include local peaks below 1 for masks softened in older versions.
        if strength < 1.0 and any(old[j] > strength for j in neighbors):
            continue
        for j in neighbors:
            if old[j] >= strength:
                continue
            if old[j] >= 0.5 * strength:
                # A previous click has already laid down a soft edge here.
                result[j] = max(result[j], strength)
                front[j] = max(front.get(j, 0.0), strength)
            else:
                front[i] = strength

    # Distance is counted in visible edge rings. Combine overlapping fronts
    # by maximum, so high-valence poles and merging fronts do not overexpose.
    for ring in range(1, width + 1):
        if not front:
            break
        t = ring / (width + 1)
        falloff = 1.0 - t * t * (3.0 - 2.0 * t)
        following = {}
        for i, strength in front.items():
            for j in _visible_neighbors(bm.verts[i]):
                if result[j] >= strength:
                    continue
                result[j] = max(result[j], strength * falloff)
                if ring < width:
                    following[j] = max(following.get(j, 0.0), strength)
        front = following
    return result


def _surface_blur_selection(bm, old, width, matrix_world):
    """Grow and feather by world-space path length over visible mesh edges."""
    from heapq import heappop, heappush
    from math import asin, isfinite, sin

    result = list(old)
    if width <= 0.0 or not isfinite(width):
        return result

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    linear = matrix_world.to_3x3()
    queue = []
    # Keep the mask exactly zero at the cutoff despite float32 coordinates.
    limit = width * (1.0 - 1e-6)

    def length(v, j):
        return (linear @ (bm.verts[j].co - v.co)).length

    # Emit from the outside edge of each local peak. This also supports
    # partial masks from Classic and multiple islands of different strengths.
    for v in bm.verts:
        peak = old[v.index]
        if v.hide or peak <= 0.0:
            continue
        neighbors = list(_visible_neighbors(v))
        if peak < 1.0 and any(old[j] > peak for j in neighbors):
            continue
        for j in neighbors:
            if old[j] >= peak:
                continue
            distance = length(v, j)
            if old[j] > 0.0:
                # Invert smoothstep on an existing soft edge. Retain the
                # sub-edge offset so repeated clicks can advance even if
                # adjacent vertices are more than half a width apart.
                t = 0.5 - sin(asin(2.0 * old[j] / peak - 1.0) / 3.0)
                distance = max(distance - width, min(distance, width * t) - width * 0.5)
            if distance < limit:
                heappush(queue, (distance, -peak, j))

    # Multi-source Dijkstra. A farther path can only help if its source is
    # stronger than every nearer one. Never sum overlapping brush strengths.
    seen = {}
    while queue:
        distance, negative_peak, i = heappop(queue)
        peak = -negative_peak
        if seen.get(i, 0.0) >= peak:
            continue
        seen[i] = peak
        t = max(0.0, distance / width)
        weight = peak * (1.0 - t) ** 2 * (1.0 + 2.0 * t)
        result[i] = max(result[i], min(peak, weight))
        v = bm.verts[i]
        for j in _visible_neighbors(v):
            if old[j] >= peak or seen.get(j, 0.0) >= peak:
                continue
            candidate = distance + length(v, j)
            if candidate < limit:
                heappush(queue, (candidate, -peak, j))
    return result


def _topology_settings(context):
    # Sculpt data can be uninitialized in Edit Mode. Use the scene's
    # Move2Grab toggle until Blender provides native automasking settings.
    sculpt = context.tool_settings.sculpt
    settings = getattr(sculpt, "mesh_automasking_settings", None)
    if hasattr(settings, "use_automasking_topology"):
        return settings
    if hasattr(sculpt, "use_automasking_topology"):
        return sculpt
    return context.scene.grab_brush_props


def _mask_point_inside(point, polygon):
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if (a[1] > y) != (b[1] > y):
            if x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
                inside = not inside
    return inside


def _mask_segments_cross(a, b, c, d):
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    if (max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0])
            or max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1])):
        return False
    return cross(a,b,c)*cross(a,b,d) <= 0 and cross(c,d,a)*cross(c,d,b) <= 0


def draw_selection_gesture(self, context):
    gesture = getattr(self, '_mask_gesture', None)
    if not gesture:
        return False
    if gesture['drag'] and len(gesture['path']) > 1:
        points = gesture['path'] + gesture['path'][:1]
        tris = []
        for a, b in zip(points, points[1:]):
            dx, dy = b[0]-a[0], b[1]-a[1]
            length = math.hypot(dx, dy)
            if length < 0.001:
                continue
            nx, ny = -dy / length, dx / length
            tris.extend(((a[0]+nx,a[1]+ny), (a[0]-nx,a[1]-ny), (b[0]+nx,b[1]+ny),
                         (a[0]-nx,a[1]-ny), (b[0]-nx,b[1]-ny), (b[0]+nx,b[1]+ny)))
        if tris:
            shader = gpu.shader.from_builtin('UNIFORM_COLOR')
            shader.bind()
            shader.uniform_float('color', (1.0,0.25,0.15,1.0) if gesture['subtract']
                                 else (0.3,1.0,0.4,1.0))
            batch_for_shader(shader, 'TRIS', {'pos':tris}).draw(shader)
    return True


def draw_selection_weights(self, context):
    if (getattr(self, '_exit_requested', False) or getattr(self, '_selection_pause', False)
            or context.area != self._brush_area or not context.space_data.overlay.show_overlays):
        return
    if self._mask_overlay_batch is _EMPTY_OVERLAY:
        return
    if self._mask_overlay_batch is None:
        positions, colors = [], []
        for obj in context.objects_in_mode_unique_data:
            if obj.type != 'MESH':
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            layer = bm.verts.layers.float.get(SELECTION_WEIGHT_LAYER)
            if layer is None:
                continue
            offset = max(obj.dimensions.length * 0.00005, 0.000001)
            normal_matrix = obj.matrix_world.inverted_safe().transposed().to_3x3()
            for tri in bm.calc_loop_triangles():
                if tri[0].face.hide:
                    continue
                weights = [max(0.0,min(1.0,loop.vert[layer])) for loop in tri]
                if not any(weights):
                    continue
                for loop, weight in zip(tri, weights):
                    normal = (normal_matrix @ loop.vert.normal).normalized()
                    positions.append(obj.matrix_world @ loop.vert.co + normal * offset)
                    colors.append((1.0, 0.38, 0.02, weight * 0.6))
        if not positions:
            self._mask_overlay_batch = _EMPTY_OVERLAY
            return
        self._mask_overlay_shader = gpu.shader.from_builtin('SMOOTH_COLOR')
        self._mask_overlay_batch = batch_for_shader(
            self._mask_overlay_shader, 'TRIS', {'pos':positions, 'color':colors})
    depth = gpu.state.depth_test_get()
    depth_mask = gpu.state.depth_mask_get()
    blend = gpu.state.blend_get()
    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE' if context.space_data.shading.show_xray else 'LESS_EQUAL')
        gpu.state.depth_mask_set(False)
        self._mask_overlay_shader.bind()
        self._mask_overlay_batch.draw(self._mask_overlay_shader)
    finally:
        gpu.state.depth_mask_set(depth_mask)
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


RADIUS_MIN = 5
RADIUS_MAX = 500
SELECTION_HIGHLIGHT_KEYS = (
    'vertex_select', 'vertex_active',
    'edge_select',   'edge_active',
    'face_select',   'face_dot',
    'editmesh_active',
    'object_active', 'object_selected',
)
_selection_highlight_saved_colors = None



def _clear_brush_draw_handlers(brush):
    if brush is None:
        return
    # A failed modal operator loses its RNA before Blender reloads the add-on.
    # Its Python attributes still hold the two viewport callback handles.
    state = object.__getattribute__(brush, "__dict__")
    for key in ("_draw_handle", "_weight_draw_handle"):
        handle = state.pop(key, None)
        if handle is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
            except (ValueError, ReferenceError):
                pass


# importlib.reload retains the previous module's globals.
_clear_brush_draw_handlers(globals().get("_active_grab_brush"))
_grab_brush_running = False
_active_grab_brush = None
BRUSH_MODE_LABELS = {
    'GRAB': 'Grab',
    'GRAB_2D': 'Grab 2D',
    'PROJECT': 'Project',
    'RELAX': 'Relax Slide',
}


def _brush_mode_label(mode):
    return BRUSH_MODE_LABELS.get(mode, mode)


def _store_brush_profile(self, context):
    # Only store these three brush-local controls. Selection and symmetry
    # intentionally remain global across all four brushes in the scene.
    if self.get("_loading_profile", False):
        return
    self["_brush_" + self.mode] = {
        "radius": self.radius, "strength": self.strength, "falloff": self.falloff,
    }


def _switch_brush_profile(self, context):
    profile = self.get("_brush_" + self.mode)
    if profile is not None:
        self["_loading_profile"] = True
        try:
            self.radius = profile["radius"]
            self.strength = profile["strength"]
            self.falloff = profile["falloff"]
        finally:
            del self["_loading_profile"]
    # A new brush inherits the current settings on its first use.
    _store_brush_profile(self, context)


def _cursor_status(context, props):
    scope = "Selected" if props.selected_only else "All"
    topology = "On" if _topology_settings(context).use_automasking_topology else "Off"
    axes = ''.join(a for a in 'XYZ' if getattr(props, "symmetry_" + a.lower()))
    if props.selection_blur_mode == 'SURFACE':
        blur = f"{props.selection_distance:.4g} BU"
    elif props.selection_blur_mode == 'GROW':
        blur = f"{props.selection_feather} rings"
    else:
        blur = "Classic"
    return (f"{_brush_mode_label(props.mode)}   {props.radius}px   {props.strength:.0%}",
            f"{scope}   Blur {blur}   Topo {topology}   Sym {axes or 'Off'}")


def _draw_cursor_status(brush, context, shader, color):
    props = context.scene.grab_brush_props
    if not props.show_cursor_status or not context.region:
        return
    lines = _cursor_status(context, props)
    font = 0
    size = max(10, int(12 * context.preferences.system.ui_scale))
    blf.size(font, size)
    pad = int(size * .55)
    line = int(size * 1.45)
    w = max(blf.dimensions(font, text)[0] for text in lines) + 2 * pad
    h = line * len(lines) + pad
    mx, my = brush.mouse_pos
    x, y = mx + 19, my - h - 18
    if x + w > context.region.width:
        x = mx - w - 19
    if y < 0:
        y = my + 18
    x = int(max(0, min(context.region.width - w, x)))
    y = int(max(0, min(context.region.height - h, y)))
    quad = [(x,y), (x+w,y), (x+w,y+h), (x,y), (x+w,y+h), (x,y+h)]
    shader.bind()
    shader.uniform_float("color", (0.012, 0.018, 0.028, 0.84))
    batch_for_shader(shader, 'TRIS', {"pos": quad}).draw(shader)
    for i, text in enumerate(lines):
        blf.position(font, x + pad, y + pad + (1-i)*line, 0)
        blf.color(font, *(color if i == 0 else (0.91, 0.93, 0.97)), 1.0)
        blf.draw(font, text)


def _normalize_strength_value(value):
    try:
        value = float(value)
    except Exception:
        return 0.5

    if value > 1.0 and value <= 100.0:
        value *= 0.01
    return max(0.0, min(1.0, value))


def _clamp_strength(props):
    raw_value = props.get("strength", props.strength)
    normalized = _normalize_strength_value(raw_value)

    try:
        current = float(props.strength)
    except Exception:
        current = None

    if current is None or abs(current - normalized) > 0.000001:
        try:
            props.strength = normalized
        except Exception:
            props["strength"] = normalized
    props["strength"] = normalized
    return normalized


def _update_strength(self, context):
    _clamp_strength(self)
    _store_brush_profile(self, context)


def _read_strength(props):
    try:
        return _normalize_strength_value(props.get("strength", props.strength))
    except Exception:
        return 0.5


def _strength_text(props):
    return "Strength: {:.3f}".format(_read_strength(props))


def _normalize_radius_value(value):
    try:
        value = int(round(float(value)))
    except Exception:
        return 80
    return max(RADIUS_MIN, min(RADIUS_MAX, value))


def _clamp_radius(props):
    normalized = _normalize_radius_value(props.get("radius", props.radius))

    try:
        current = int(props.radius)
    except Exception:
        current = None

    if current is None or current != normalized:
        try:
            props.radius = normalized
        except Exception:
            props["radius"] = normalized
    props["radius"] = normalized
    return normalized


def _update_radius(self, context):
    _clamp_radius(self)
    _store_brush_profile(self, context)


def _read_radius(props):
    try:
        return _normalize_radius_value(props.get("radius", props.radius))
    except Exception:
        return 80


def _radius_text(props):
    return "Radius: {} px".format(_read_radius(props))


def _tolerance_text(props):
    return "Threshold: {:.4f}".format(props.symmetry_tolerance)


def _selection_highlight_colors():
    v3d = bpy.context.preferences.themes[0].view_3d
    colors = {}
    for key in SELECTION_HIGHLIGHT_KEYS:
        color = getattr(v3d, key, None)
        if color is not None:
            colors[key] = tuple(color)
    return colors


def _colors_are_visible(colors):
    for color in colors.values():
        if len(color) == 4 and color[3] > 0.0:
            return True
        if len(color) == 3 and max(color) > 0.0:
            return True
    return False


def _apply_selection_highlight_visible(visible):
    global _selection_highlight_saved_colors

    v3d = bpy.context.preferences.themes[0].view_3d
    if visible:
        colors = _selection_highlight_saved_colors or _selection_highlight_colors()
        for key, color in colors.items():
            try:
                setattr(v3d, key, color)
            except Exception:
                pass
        return

    current_colors = _selection_highlight_colors()
    if _colors_are_visible(current_colors):
        _selection_highlight_saved_colors = current_colors

    for key in SELECTION_HIGHLIGHT_KEYS:
        color = getattr(v3d, key, None)
        if color is None:
            continue
        try:
            if len(color) == 4:
                setattr(v3d, key, (color[0], color[1], color[2], 0.0))
            elif len(color) == 3:
                setattr(v3d, key, (0.0, 0.0, 0.0))
        except Exception:
            pass


def _update_selected_only(self, context):
    _apply_selection_highlight_visible(True)


# ─────────────────────────────────────────────
# Brush circle draw
# ─────────────────────────────────────────────
def draw_brush_circle(self, context):
    if context.area != self._brush_area or getattr(self, "_exit_requested", False):
        return
    if draw_selection_gesture(self, context):
        return
    if getattr(self, "_selection_pause", False):
        return
    if not hasattr(self, 'mouse_pos') or self.mouse_pos is None:
        return

    # Sync brush parameters from props so the circle reflects live slider changes
    try:
        _dp = context.scene.grab_brush_props
        self.radius = _normalize_radius_value(_dp.radius)
        self.strength = _normalize_strength_value(_dp.strength)
        self.mode = _dp.mode
    except Exception:
        pass

    if getattr(self, 'is_grabbing', False) or getattr(self, '_box_select_mode', False):
        return

    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')

    cx, cy = self.mouse_pos
    r = max(1, self.radius)
    segments = 96
    color = ((1.0, 0.45, 0.0) if context.scene.grab_brush_props.selected_only
             else (1.0, 1.0, 1.0))

    shader.bind()

    def screen_ring_verts(radius):
        verts = []
        for i in range(segments + 1):
            angle = 2 * math.pi * i / segments
            verts.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
        return verts

    def surface_hit():
        if getattr(self, 'mode', None) not in {'GRAB', 'RELAX'}:
            self._surface_cursor_location = None
            self._surface_cursor_normal = None
            self._surface_cursor_tangent_x = None
            return None
        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return None
        origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, self.mouse_pos)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, self.mouse_pos)
        result, location, normal, index, obj_hit, matrix = context.scene.ray_cast(
            context.view_layer.depsgraph, origin, direction
        )
        if not result or not (obj_hit and obj_hit.type == 'MESH'):
            self._surface_cursor_location = None
            self._surface_cursor_normal = None
            self._surface_cursor_tangent_x = None
            return None
        depsgraph = context.view_layer.depsgraph
        face_index = index

        def smooth_world_normal(obj_eval, local_point, fallback_local_normal, local_face_index):
            mesh_eval = obj_eval.data
            local_normal = fallback_local_normal.normalized()
            if local_face_index is not None and 0 <= local_face_index < len(mesh_eval.polygons):
                poly = mesh_eval.polygons[local_face_index]
                normal_sum = Vector((0.0, 0.0, 0.0))
                total_weight = 0.0
                corner_normals = getattr(mesh_eval, 'corner_normals', None)
                for loop_index in poly.loop_indices:
                    vertex_index = mesh_eval.loops[loop_index].vertex_index
                    vertex = mesh_eval.vertices[vertex_index]
                    sample_normal = None
                    if corner_normals is not None and loop_index < len(corner_normals):
                        sample_normal = corner_normals[loop_index].vector
                    if sample_normal is None or sample_normal.length <= 1e-6:
                        sample_normal = vertex.normal
                    distance = (vertex.co - local_point).length
                    weight = 1.0 / max(distance * distance, 1e-8)
                    normal_sum += sample_normal * weight
                    total_weight += weight
                if total_weight > 0.0 and normal_sum.length > 1e-6:
                    local_normal = normal_sum.normalized()
            normal_matrix = obj_eval.matrix_world.to_3x3().inverted().transposed()
            return (normal_matrix @ local_normal).normalized()

        try:
            obj_eval = obj_hit.evaluated_get(depsgraph)
            inv = obj_eval.matrix_world.inverted()
            local_location = inv @ location
            scale = obj_eval.matrix_world.to_scale()
            max_scale = max(abs(scale.x), abs(scale.y), abs(scale.z), 1e-6)
            nearest_distance = max(self._pixel_to_world_radius(context, location) * 0.35 / max_scale, 0.001)
            try:
                nearest = obj_eval.closest_point_on_mesh(local_location, distance=nearest_distance, depsgraph=depsgraph)
            except TypeError:
                nearest = obj_eval.closest_point_on_mesh(local_location, distance=nearest_distance)
            if nearest and nearest[0]:
                _, nearest_location, nearest_normal, nearest_index = nearest
                location = obj_eval.matrix_world @ nearest_location
                if nearest_index is not None and nearest_index >= 0:
                    face_index = nearest_index
                normal = smooth_world_normal(obj_eval, nearest_location, nearest_normal, face_index)
            elif face_index is not None and 0 <= face_index < len(obj_eval.data.polygons):
                normal = smooth_world_normal(obj_eval, local_location, obj_eval.data.polygons[face_index].normal, face_index)
        except Exception:
            normal = normal.normalized()

        view_dir = direction.normalized()
        if normal.dot(view_dir) > 0.0:
            normal.negate()

        prev_location = getattr(self, '_surface_cursor_location', None)
        prev_normal = getattr(self, '_surface_cursor_normal', None)
        if prev_location is not None:
            max_snap = max(self._pixel_to_world_radius(context, location) * 2.0, 0.001)
            if (location - prev_location).length <= max_snap:
                location = prev_location.lerp(location, 0.45)
        if prev_normal is not None and prev_normal.length > 0.0:
            if prev_normal.dot(normal) < 0.0:
                normal.negate()
            normal = prev_normal.lerp(normal, 0.28).normalized()

        self._surface_cursor_location = location.copy()
        self._surface_cursor_normal = normal.copy()
        return location.copy(), normal.copy(), view_dir, obj_hit, face_index

    def surface_ring_verts(hit, radius_scale=1.0):
        location, normal, view_dir = hit[:3]
        world_radius = self._pixel_to_world_radius(context, location) * radius_scale
        prev_tangent = getattr(self, '_surface_cursor_tangent_x', None)
        tangent_x = None
        if prev_tangent is not None and prev_tangent.length > 0.0:
            tangent_x = prev_tangent - normal * prev_tangent.dot(normal)
        if tangent_x is None or tangent_x.length < 1e-6:
            tangent_x = normal.cross(view_dir)
        if tangent_x.length < 1e-6:
            tangent_x = normal.cross(Vector((0.0, 0.0, 1.0)))
        if tangent_x.length < 1e-6:
            tangent_x = normal.cross(Vector((1.0, 0.0, 0.0)))
        tangent_x.normalize()
        if prev_tangent is not None and prev_tangent.length > 0.0 and tangent_x.dot(prev_tangent) < 0.0:
            tangent_x.negate()
        self._surface_cursor_tangent_x = tangent_x.copy()
        tangent_y = normal.cross(tangent_x).normalized()

        verts = []
        for i in range(segments + 1):
            angle = 2 * math.pi * i / segments
            world_pos = location + (tangent_x * math.cos(angle) + tangent_y * math.sin(angle)) * world_radius
            screen_pos = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, world_pos)
            if screen_pos is None:
                return None
            verts.append((screen_pos.x, screen_pos.y))
        return verts

    def iter_active_vertex_world_positions():
        try:
            bm = self._get_bmesh()
            allowed = self._get_selected_indices(bm)
            if bm is not None:
                for v in bm.verts:
                    if allowed is not None and v.index not in allowed:
                        continue
                    yield self.obj.matrix_world @ v.co
            else:
                for v in self.mesh.vertices:
                    yield self.obj.matrix_world @ Vector(v.co)
        except Exception:
            return

    def nearest_vertex_dot(hit):
        mode = getattr(self, 'mode', None)
        if mode == 'GRAB_2D':
            return None

        def brush_surface_contact():
            region = context.region
            rv3d = context.region_data
            if region is None or rv3d is None:
                return None
            origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, self.mouse_pos)
            direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, self.mouse_pos)
            result, location, normal, index, obj_hit, matrix = context.scene.ray_cast(
                context.view_layer.depsgraph, origin, direction
            )
            if not result or not (obj_hit and obj_hit.type == 'MESH'):
                return None
            screen_pos = view3d_utils.location_3d_to_region_2d(region, rv3d, location)
            if screen_pos is None:
                return None
            mx, my = self.mouse_pos
            contact_px = math.sqrt((screen_pos.x - mx) ** 2 + (screen_pos.y - my) ** 2)
            if contact_px > r:
                return None
            return location

        best_screen = None
        best_dist = float('inf')

        if mode == 'GRAB':
            if not hit:
                return None
            hit_location, _, _, obj_hit, face_index = hit
            world_radius = self._pixel_to_world_radius(context, hit_location)
            try:
                if obj_hit and face_index is not None and 0 <= face_index < len(obj_hit.data.polygons):
                    for vertex_index in obj_hit.data.polygons[face_index].vertices:
                        world_pos = obj_hit.matrix_world @ obj_hit.data.vertices[vertex_index].co
                        dist = (world_pos - hit_location).length
                        if dist > world_radius or dist >= best_dist:
                            continue
                        screen_pos = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, world_pos)
                        if screen_pos is None:
                            continue
                        best_dist = dist
                        best_screen = (screen_pos.x, screen_pos.y)
                    if best_screen is not None:
                        return best_screen
            except Exception:
                pass

            for world_pos in iter_active_vertex_world_positions():
                dist = (world_pos - hit_location).length
                if dist > world_radius or dist >= best_dist:
                    continue
                screen_pos = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, world_pos)
                if screen_pos is None:
                    continue
                best_dist = dist
                best_screen = (screen_pos.x, screen_pos.y)
            return best_screen

        if brush_surface_contact() is None:
            return None

        mx, my = self.mouse_pos
        best_dist = float('inf')
        for world_pos in iter_active_vertex_world_positions():
            screen_pos = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, world_pos)
            if screen_pos is None:
                continue
            dist = math.sqrt((screen_pos.x - mx) ** 2 + (screen_pos.y - my) ** 2)
            if dist > r or dist >= best_dist:
                continue
            best_dist = dist
            best_screen = (screen_pos.x, screen_pos.y)
        return best_screen

    hit = surface_hit()
    outer_verts = surface_ring_verts(hit) if hit else None
    if outer_verts is None:
        outer_verts = screen_ring_verts(r)

    draw_inner = False
    inner_verts = None
    if getattr(self, 'mode', None) in {'GRAB', 'RELAX'}:
        strength_ratio = 0.12 + 0.68 * max(0.0, min(1.0, getattr(self, 'strength', 0.5)))
        if hit:
            inner_verts = surface_ring_verts(hit, strength_ratio)
        if inner_verts is None:
            inner_verts = screen_ring_verts(max(2.0, r * strength_ratio))
        draw_inner = True

    if hit:
        center_2d = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, hit[0])
        if center_2d is not None:
            cx, cy = center_2d.x, center_2d.y

    def draw_lines(verts, col, width):
        # Build thick lines by tessellating each segment into quads,
        # which is the 5.1-compatible alternative to line_width_set.
        if len(verts) < 2:
            return
        half = width * 0.5
        tris = []
        for i in range(len(verts) - 1):
            x0, y0 = verts[i]
            x1, y1 = verts[i + 1]
            dx, dy = x1 - x0, y1 - y0
            length = math.sqrt(dx * dx + dy * dy)
            if length < 1e-6:
                continue
            nx, ny = -dy / length * half, dx / length * half
            tris.extend([
                (x0 + nx, y0 + ny), (x0 - nx, y0 - ny), (x1 + nx, y1 + ny),
                (x0 - nx, y0 - ny), (x1 - nx, y1 - ny), (x1 + nx, y1 + ny),
            ])
        if tris:
            shader.uniform_float("color", col)
            batch_for_shader(shader, 'TRIS', {"pos": tris}).draw(shader)

    draw_lines(outer_verts, (0.0, 0.0, 0.0, 0.35), 3.0)
    draw_lines(outer_verts, (color[0], color[1], color[2], 0.95), 2.2)

    if draw_inner and inner_verts:
        draw_lines(inner_verts, (color[0], color[1], color[2], 0.55), 1.2)

    dot_center = nearest_vertex_dot(hit) if getattr(self, 'mode', None) == 'GRAB' else None
    if dot_center is not None:
        dot_x, dot_y = dot_center
        dot_radius = 3.0
        dot_verts = []
        for i in range(16):
            a1 = 2 * math.pi * i / 16
            a2 = 2 * math.pi * (i + 1) / 16
            dot_verts.extend((
                (dot_x, dot_y),
                (dot_x + dot_radius * math.cos(a1), dot_y + dot_radius * math.sin(a1)),
                (dot_x + dot_radius * math.cos(a2), dot_y + dot_radius * math.sin(a2)),
            ))
        dot_batch = batch_for_shader(shader, 'TRIS', {"pos": dot_verts})
        shader.uniform_float("color", (color[0], color[1], color[2], 1.0))
        dot_batch.draw(shader)

    _draw_cursor_status(self, context, shader, color)

    # Persistent "Selected Only" indicator
    if getattr(self, 'selected_only', False) and context.region is not None:
        font_id = 0
        msg = "[ Selected Only ]"
        blf.size(font_id, 16)
        text_w, text_h = blf.dimensions(font_id, msg)
        x = (context.region.width - text_w) * 0.5
        y = context.region.height - text_h - 16
        pad_x, pad_y = 10.0, 6.0
        bg = [(x - pad_x, y - pad_y), (x + text_w + pad_x, y - pad_y),
              (x + text_w + pad_x, y + text_h + pad_y), (x - pad_x, y - pad_y),
              (x + text_w + pad_x, y + text_h + pad_y), (x - pad_x, y + text_h + pad_y)]
        shader.bind()
        shader.uniform_float("color", (0.0, 0.0, 0.0, 0.55))
        batch_for_shader(shader, 'TRIS', {"pos": bg}).draw(shader)
        blf.position(font_id, x, y, 0)
        blf.color(font_id, color[0], color[1], color[2], 1.0)
        blf.draw(font_id, msg)

    gpu.state.blend_set('NONE')


# ─────────────────────────────────────────────
# Main operator
# ─────────────────────────────────────────────
class OBJECT_OT_grab_brush(bpy.types.Operator):
    bl_idname = "object.grab_brush"
    bl_label = "Grab Brush"
    bl_description = "Move, relax, and project vertices with Move2Grab brushes"
    bl_options = {'REGISTER', 'UNDO'}

    use_current_mode: bpy.props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return (
            context.active_object is not None
            and context.active_object.type == 'MESH'
            and context.mode == 'EDIT_MESH'
        )

    def invoke(self, context, event):
        if _grab_brush_running:
            return {'CANCELLED'}
        try:
            return self._invoke_brush(context, event)
        except Exception:
            self._finish(context)
            raise

    def _invoke_brush(self, context, event):
        # The working object is ALWAYS the active object — fixed for the lifetime of the operator.
        self.obj = context.active_object
        self.mesh = self.obj.data
        self.in_edit_mode = (context.mode == 'EDIT_MESH')

        self.mouse_pos = (event.mouse_region_x, event.mouse_region_y)
        self.is_grabbing = False
        self.grabbed_verts = []        # [(index, weight)]
        self.grab_point_world = None
        self.last_mouse = None

        props = context.scene.grab_brush_props
        _store_brush_profile(props, context)
        if not self.use_current_mode:
            props.mode = 'GRAB_2D'
        _clamp_radius(props)
        _clamp_strength(props)
        self.radius = props.radius
        self.strength = props.strength
        self.falloff = props.falloff
        self.selected_only = props.selected_only
        self.mode = props.mode

        # radius adjust mode
        self.resize_mode = None
        self.resize_init_mouse = None
        self.resize_init_value = None

        # Shift smooth mode
        self.shift_held = False
        self.neighbor_map = {}

        # Sculpt-style smooth state (built lazily, shared across strokes)
        self._smooth_neighbor_map = None
        self._smooth_initialized = False

        # symmetry
        self._sculpt_symmetry = props.sculpt_symmetry
        self._sculpt_signs = self._stroke_symmetry_signs(props)
        self.mirror_tolerance = props.symmetry_tolerance
        self.mirror_groups = []   # [(sign_vec, [(p_idx, m_idx, weight), ...])]

        # History entries store the byte estimate and compact snapshot.
        self.undo_stack = []
        self.redo_stack = []
        self.pre_stroke_snap = []

        # box-select passthrough state
        self._box_select_mode = False

        self._selection_before = None
        self._mask_gesture = None
        self._mask_overlay_batch = None
        self._stroke_selection_weights = None
        self._topology_vertices = None
        self._hidden_selection = {}
        self._brush_area = context.area
        self._sync_selection_weights(self._mask_meshes(context))

        # Smoothed Sculpt-like surface cursor state for the default Grab brush.
        self._surface_cursor_location = None
        self._surface_cursor_normal = None
        self._surface_cursor_tangent_x = None

        # Transient on-screen brush switch message.
        self._brush_status_message = None
        self._brush_status_message_until = 0.0

        # Absolute-displacement grab data (populated in _start_grab)
        self.grab_origin_2d = (0, 0)
        self.grab_point_world_original = None
        self.grab_orig_co = {}

        # Keep selection visible independently of the brush restriction toggle.
        self._save_selection_colors()
        self._apply_selection_colors(visible=True)

        global _grab_brush_running, _active_grab_brush
        _grab_brush_running = True
        _active_grab_brush = self
        self._exit_requested = False
        self._selection_pause = False

        args = (self, context)
        self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_brush_circle, args, 'WINDOW', 'POST_PIXEL'
        )

        self._weight_draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_selection_weights, args, 'WINDOW', 'POST_VIEW')

        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def _mask_meshes(self, context):
        return [obj.data for obj in context.objects_in_mode_unique_data if obj.type == 'MESH']

    def _sync_selection_weights(self, meshes):
        # A native selection operation may have changed the binary flags.
        for mesh in meshes:
            bm = bmesh.from_edit_mesh(mesh)
            layer = bm.verts.layers.float.get(SELECTION_WEIGHT_LAYER)
            if layer is not None:
                for v in bm.verts:
                    if not v.hide:
                        if not v.select:
                            v[layer] = 0.0
                        elif v[layer] <= 0.0:
                            v[layer] = 1.0
        self._mask_overlay_batch = None

    def _selection_weight(self, index):
        weights = getattr(self, '_stroke_selection_weights', None)
        return weights[index] if self.selected_only and weights is not None else 1.0

    def _refresh_selection_weights(self, bm):
        self._stroke_selection_weights = None
        if bm is not None and self.selected_only:
            layer = bm.verts.layers.float.get(SELECTION_WEIGHT_LAYER)
            if layer is not None:
                self._stroke_selection_weights = [
                    max(0.0, min(1.0, v[layer])) if v.select and not v.hide else 0.0
                    for v in bm.verts]

    def _pick_edit_surface(self, context, mouse, objects=None):
        # Raycast the live edit mesh, excluding hidden faces and avoiding stale
        # evaluated polygon indices after modifiers or visibility edits.
        from mathutils.bvhtree import BVHTree
        origin = view3d_utils.region_2d_to_origin_3d(context.region, context.region_data, mouse)
        direction = view3d_utils.region_2d_to_vector_3d(context.region, context.region_data, mouse)
        best = None
        best_distance = float('inf')
        if objects is None:
            objects = context.objects_in_mode_unique_data
        for obj in objects:
            if obj.type != 'MESH' or obj.mode != 'EDIT':
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            bm.verts.index_update()
            bm.faces.ensure_lookup_table()
            bm.faces.index_update()
            faces = [f for f in bm.faces if not f.hide]
            if not faces:
                continue
            tree = BVHTree.FromPolygons([v.co for v in bm.verts],
                                       [[v.index for v in f.verts] for f in faces])
            inv = obj.matrix_world.inverted_safe()
            ray = (inv.to_3x3() @ direction).normalized()
            location, _, index, _ = tree.ray_cast(inv @ origin, ray)
            if location is None:
                continue
            world = obj.matrix_world @ location
            distance = (world-origin).length
            if distance < best_distance:
                best_distance = distance
                best = (obj, faces[index].index, world)
        return best

    @staticmethod
    def _connected_vertices(bm, seed, permitted=None):
        if seed is None or (permitted is not None and seed not in permitted):
            return set()
        found = {seed}
        pending = [seed]
        while pending:
            index = pending.pop()
            for edge in bm.verts[index].link_edges:
                other = edge.other_vert(bm.verts[index]).index
                if other not in found and (permitted is None or other in permitted):
                    found.add(other)
                    pending.append(other)
        return found

    def _begin_topology_mask(self, context, bm, mouse):
        self._topology_vertices = None
        if bm is None or not _topology_settings(context).use_automasking_topology:
            return
        bm.verts.index_update()
        hit = self._pick_edit_surface(context, mouse, [self.obj])
        seed, center = None, None
        if hit is not None:
            _, face_index, center = hit
            seed = min(bm.faces[face_index].verts,
                       key=lambda v: (self.obj.matrix_world @ v.co-center).length_squared).index
        else:
            # Grab 2D can start near a silhouette or on a wire-only mesh.
            candidates = []
            for v in bm.verts:
                if v.hide:
                    continue
                screen = view3d_utils.location_3d_to_region_2d(
                    context.region, context.region_data, self.obj.matrix_world @ v.co)
                if screen is not None:
                    distance = math.dist(screen, mouse)
                    if distance <= self.radius:
                        candidates.append((distance, v.index))
            if candidates:
                seed = min(candidates)[1]
                center = self.obj.matrix_world @ bm.verts[seed].co
        permitted = {v.index for v in bm.verts if not v.hide}
        # Sculpt Grab also excludes parts connected only outside the initial
        # brush footprint. Grab 2D uses its screen-space footprint here.
        if seed is not None and self.mode in {'GRAB', 'GRAB_2D'}:
            if self.mode == 'GRAB':
                radius = self._pixel_to_world_radius(context, center)
                permitted = {v.index for v in bm.verts if v.index in permitted
                             and (self.obj.matrix_world @ v.co-center).length <= radius}
            else:
                footprint = set()
                for v in bm.verts:
                    if v.index not in permitted:
                        continue
                    screen = view3d_utils.location_3d_to_region_2d(
                        context.region, context.region_data, self.obj.matrix_world @ v.co)
                    if screen is not None and math.dist(screen, mouse) <= self.radius:
                        footprint.add(v.index)
                permitted = footprint
            # Keep the picked face's seed even on coarse geometry.
            permitted.add(seed)
        self._topology_vertices = self._connected_vertices(bm, seed, permitted)

    def _lasso_hits(self, context, polygon, element='VERT'):
        before = self._selection_snapshot(context)
        hits = {}
        try:
            bpy.ops.mesh.select_mode(type=element, use_extend=False, use_expand=False)
            bpy.ops.view3d.select_lasso('EXEC_DEFAULT', False, mode='SET',
                                      path=[{'name': str(i), 'loc': p, 'time': i * 0.01}
                                            for i, p in enumerate(polygon)])
            for mesh in self._mask_meshes(context):
                bm = bmesh.from_edit_mesh(mesh)
                elements = bm.faces if element == 'FACE' else bm.verts
                hits[mesh] = {i for i, item in enumerate(elements) if item.select and not item.hide}
        finally:
            self._restore_snapshot(before, context)
        return hits

    def _apply_visibility_gesture(self, context, gesture):
        meshes = self._mask_meshes(context)
        if not gesture['drag']:
            surface = self._pick_edit_surface(context, gesture['path'][0])
            if surface is None:
                if gesture['hit'] is None:
                    self._visibility_edit(context, meshes, 'SHOW')
                return
            obj, face_index, _ = surface
            bm = bmesh.from_edit_mesh(obj.data)
            bm.verts.index_update()
            bm.faces.index_update()
            face = bm.faces[face_index]
            layer = bm.faces.layers.int.get('.sculpt_face_set')
            if layer is not None:
                group = {f.index for f in bm.faces if abs(f[layer]) == abs(face[layer])}
            else:
                connected = self._connected_vertices(bm, face.verts[0].index)
                group = {f.index for f in bm.faces if f.verts[0].index in connected}
            hits = {obj.data: {'faces': group, 'verts': set()}}
            partly_hidden = any(f.hide for mesh in meshes for f in bmesh.from_edit_mesh(mesh).faces)
            action = 'HIDE' if gesture['subtract'] or partly_hidden else 'ISOLATE'
            self._visibility_edit(context, meshes, action, hits)
            return
        polygon = gesture['path']
        hits = {}
        if len(polygon) >= 3:
            faces = self._lasso_hits(context, polygon, 'FACE')
            # Wire-only objects have no faces to select.
            wire_meshes = [m for m in meshes if not len(bmesh.from_edit_mesh(m).faces)]
            vertices = self._lasso_hits(context, polygon) if wire_meshes else {}
            hits = {m: {'faces': faces.get(m, set()), 'verts': vertices.get(m, set())}
                    for m in meshes}
        if any(h['faces'] or h['verts'] for h in hits.values()):
            self._visibility_edit(context, meshes, 'HIDE' if gesture['subtract'] else 'ISOLATE', hits)
        elif (not gesture['subtract'] and gesture['hit'] is None
              and not self._mask_polygon_overlaps_mesh(context, polygon)):
            self._visibility_edit(context, meshes, 'INVERT')

    def _visibility_edit(self, context, meshes, action, hits=None):
        if not hasattr(self, '_hidden_selection'):
            self._hidden_selection = {}
        for mesh in meshes:
            bm = bmesh.from_edit_mesh(mesh)
            bm.verts.index_update()
            bm.edges.index_update()
            bm.faces.index_update()
            elements = (bm.verts, bm.edges, bm.faces)
            old_hide = [[item.hide for item in group] for group in elements]
            old_select = [[item.select for item in group] for group in elements]
            memory = self._hidden_selection.setdefault(mesh, [{}, {}, {}])
            weight_layer = bm.verts.layers.float.get(SELECTION_WEIGHT_LAYER)
            target = (hits or {}).get(mesh, {'faces': set(), 'verts': set()})
            def hidden(old, inside):
                if action == 'SHOW': return False
                if action == 'INVERT': return not old
                if action == 'HIDE': return old or inside
                return old or not inside
            face_hide = [hidden(old_hide[2][f.index], f.index in target['faces'])
                         for f in bm.faces]
            vert_hide = [(all(face_hide[f.index] for f in v.link_faces) if v.link_faces else
                          hidden(old_hide[0][v.index], v.index in target['verts']))
                         for v in bm.verts]
            edge_hide = [(all(face_hide[f.index] for f in e.link_faces) if e.link_faces else
                          any(vert_hide[v.index] for v in e.verts)) for e in bm.edges]
            new_hide = (vert_hide, edge_hide, face_hide)
            # BMesh ignores select changes on hidden elements. Unhide during
            # this transaction, restore the flags, then apply visibility last.
            for group in elements:
                for item in group:
                    item.hide = False
            for kind in (2, 1, 0):
                for i, item in enumerate(elements[kind]):
                    if new_hide[kind][i]:
                        if not old_hide[kind][i]:
                            memory[kind][i] = old_select[kind][i]
                        item.select = False
                    else:
                        fallback = old_select[kind][i]
                        if old_hide[kind][i] and weight_layer is not None:
                            verts = (item,) if kind == 0 else item.verts
                            fallback = all(v[weight_layer] > 0.0 for v in verts)
                        item.select = memory[kind].pop(i, fallback)
            for group, flags_hidden in zip(elements, new_hide):
                for item, is_hidden in zip(group, flags_hidden):
                    item.hide = is_hidden
            if not any(memory):
                self._hidden_selection.pop(mesh, None)
            bm.select_history.validate()
            if bm.faces.active is not None and bm.faces.active.hide:
                bm.faces.active = None
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        self._mask_overlay_batch = None
        self._reset_surface_cursor()
        context.area.tag_redraw()

    def _mask_hit_object(self, context, mouse):
        origin = view3d_utils.region_2d_to_origin_3d(context.region, context.region_data, mouse)
        direction = view3d_utils.region_2d_to_vector_3d(context.region, context.region_data, mouse)
        hit, _, _, _, obj, _ = context.scene.ray_cast(
            context.evaluated_depsgraph_get(), origin, direction)
        return obj if hit and obj is not None and obj.type == 'MESH' else None

    def _mask_gesture_begin(self, context, event):
        mouse = (event.mouse_region_x, event.mouse_region_y)
        self._sync_selection_weights(self._mask_meshes(context))
        self._mask_gesture = {
            'path': [mouse], 'drag': False, 'ctrl': event.ctrl,
            'visibility': event.ctrl and getattr(event, 'shift', False),
            'move_path': False, 'last_mouse': mouse,
            'subtract': event.alt, 'hit': self._mask_hit_object(context, mouse),
            'threshold': max(4, getattr(context.preferences.inputs,
                'drag_threshold_tablet' if getattr(event, 'is_tablet', False)
                else 'drag_threshold_mouse', 4)),
        }
        self.mouse_pos = mouse

    def _mask_gesture_modal(self, context, event):
        gesture = self._mask_gesture
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self._mask_gesture = None
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'SPACE' and gesture.get('visibility'):
            gesture['move_path'] = event.value == 'PRESS'
        if event.type in {'MOUSEMOVE', 'LEFTMOUSE'}:
            point = (event.mouse_region_x, event.mouse_region_y)
            if gesture.get('move_path') and gesture['drag'] and event.type == 'MOUSEMOVE':
                dx = point[0] - gesture['last_mouse'][0]
                dy = point[1] - gesture['last_mouse'][1]
                gesture['path'] = [(x+dx, y+dy) for x, y in gesture['path']]
                gesture['last_mouse'] = point
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            gesture['last_mouse'] = point
            start = gesture['path'][0]
            threshold = gesture['threshold']
            if math.dist(point, start) >= threshold:
                gesture['drag'] = True
            if gesture['drag'] and math.dist(point, gesture['path'][-1]) >= 2:
                gesture['path'].append(point)
            self.mouse_pos = point
        # Click uses the modifiers at press, even if Alt is released first.
        # Ctrl-drag can switch between add/subtract by pressing/releasing Alt.
        # Alt-only drags remain subtractive even if Alt is released first.
        if gesture['ctrl'] and gesture['drag']:
            gesture['subtract'] = event.alt
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            self._mask_gesture = None
            before = self._selection_snapshot(context)
            try:
                if gesture.get('visibility'):
                    self._apply_visibility_gesture(context, gesture)
                else:
                    self._apply_mask_gesture(context, gesture)
            except Exception as error:
                self._restore_snapshot(before, context)
                self.report({'WARNING'}, 'Selection cancelled: ' + str(error))
            else:
                if self._current_snapshot(before) != before:
                    self._record_edit(context, before)
            self._mask_overlay_batch = None
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def _apply_mask_gesture(self, context, gesture):
        meshes = self._mask_meshes(context)
        if not gesture['drag']:
            if not gesture['ctrl']:
                return  # Alt-only click is not a blur/invert shortcut.
            hit = gesture['hit']
            if hit is None:
                action = 'INVERT'
            elif getattr(hit, 'original', hit).data in meshes:
                action = 'SHARPEN' if gesture['subtract'] else 'BLUR'
            else:
                return  # Another visible object is not empty background.
            self._mask_edit(context, meshes, action)
            return

        polygon = gesture['path']
        if len(polygon) < 3:
            # A short straight background stroke still means clear.
            if (gesture['ctrl'] and not gesture['subtract'] and gesture['hit'] is None
                    and not self._mask_polygon_overlaps_mesh(context, polygon)):
                self._mask_edit(context, meshes, 'CLEAR')
            return
        hits = self._lasso_hits(context, polygon)
        if any(hits.values()):
            self._mask_edit(context, meshes, 'SUB' if gesture['subtract'] else 'ADD', hits)
        elif (gesture['ctrl'] and not gesture['subtract'] and gesture['hit'] is None
              and not self._mask_polygon_overlaps_mesh(context, polygon)):
            self._mask_edit(context, meshes, 'CLEAR')

    def _mask_polygon_overlaps_mesh(self, context, polygon):
        # Empty lasso must not clear if it covers a face but misses its vertices,
        # surrounds an object, or passes across an unselectable visible object.
        bounds = (min(p[0] for p in polygon), min(p[1] for p in polygon),
                  max(p[0] for p in polygon), max(p[1] for p in polygon))
        for obj in context.visible_objects:
            if obj.type != 'MESH':
                continue
            if obj.mode == 'EDIT':
                bm = bmesh.from_edit_mesh(obj.data)
                bm.verts.index_update()
                verts, faces = bm.verts, bm.faces
                face_indices = [[v.index for v in f.verts] for f in faces if not f.hide]
            else:
                verts = obj.data.vertices
                face_indices = [list(f.vertices) for f in obj.data.polygons if not f.hide]
            projected = [view3d_utils.location_3d_to_region_2d(
                context.region, context.region_data, obj.matrix_world @ v.co) for v in verts]
            if any(p is not None and not v.hide and _mask_point_inside(p, polygon)
                   for v, p in zip(verts, projected)):
                return True
            for indices in face_indices:
                face = [projected[i] for i in indices]
                if any(p is None for p in face):
                    continue
                if (max(p[0] for p in face) < bounds[0] or min(p[0] for p in face) > bounds[2]
                        or max(p[1] for p in face) < bounds[1] or min(p[1] for p in face) > bounds[3]):
                    continue
                if any(_mask_point_inside(p, face) for p in polygon):
                    return True
                if any(_mask_segments_cross(a, b, c, d)
                       for a, b in zip(polygon, polygon[1:] + polygon[:1])
                       for c, d in zip(face, face[1:] + face[:1])):
                    return True
        return False

    def _mask_edit(self, context, meshes, action, hits=None):
        if action in {'BLUR', 'SHARPEN', 'GROW', 'SHRINK'} and not any(
                v.select and not v.hide for mesh in meshes
                for v in bmesh.from_edit_mesh(mesh).verts):
            return
        bpy.ops.mesh.select_mode(type='VERT', use_extend=False, use_expand=False)
        for mesh in meshes:
            bm = bmesh.from_edit_mesh(mesh)
            bm.verts.ensure_lookup_table()
            bm.verts.index_update()
            layer = bm.verts.layers.float.get(SELECTION_WEIGHT_LAYER)
            if layer is None:
                layer = bm.verts.layers.float.new(SELECTION_WEIGHT_LAYER)
                for v in bm.verts:
                    v[layer] = 1.0 if v.select else 0.0
            old = [max(0.0, min(1.0, v[layer])) for v in bm.verts]
            props = context.scene.grab_brush_props
            grown = None
            if action == 'BLUR' and props.selection_blur_mode == 'GROW':
                grown = _grow_blur_selection(bm, old, props.selection_feather)
            elif action == 'BLUR' and props.selection_blur_mode == 'SURFACE':
                ob = next(o for o in context.objects_in_mode_unique_data if o.data == mesh)
                grown = _surface_blur_selection(bm, old, props.selection_distance, ob.matrix_world)
            for i, v in enumerate(bm.verts):
                if v.hide:
                    continue
                weight = old[i]
                if action == 'INVERT':
                    weight = 1.0 - weight
                elif action == 'CLEAR':
                    weight = 0.0
                elif action in {'ADD', 'SUB'}:
                    if i in hits.get(mesh, ()):
                        weight = 1.0 if action == 'ADD' else 0.0
                elif action in {'GROW', 'SHRINK'}:
                    # One synchronous grayscale dilation or erosion. A mesh
                    # boundary or a hidden neighbor is not a zero-weight sample.
                    combine = max if action == 'GROW' else min
                    for j in _visible_neighbors(v):
                        weight = combine(weight, old[j])
                elif grown is not None:
                    weight = grown[i]
                elif action == 'BLUR':
                    neighbors = list(_visible_neighbors(v))
                    if neighbors:
                        weight = 0.5 * weight + 0.5 * sum(old[n] for n in neighbors) / len(neighbors)
                elif action == 'SHARPEN':
                    # A slight bias resolves exact 0.5 plateaus instead of
                    # leaving them at the same strength on every click.
                    weight = (weight - 0.5) * 1.8 + 0.53
                v[layer] = max(0.0, min(1.0, weight))
                v.select = v[layer] > 0.0
            bm.select_flush_mode()
            bm.select_history.validate()
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        self._mask_overlay_batch = None
        self._reset_surface_cursor()
        context.area.tag_redraw()

    def _record_edit(self, context, snap):
        self.redo_stack.clear()
        self._push_history(context, self.undo_stack, snap)

    def _push_history(self, context, stack, snap):
        # Keep only contiguous undo/redo sequences. Never skip a missing step.
        if isinstance(snap, list):
            snap = _Positions(snap)
        cost = _history_size(snap) + 128
        limit = context.scene.grab_brush_props.undo_budget_mb * 1024 * 1024
        if cost > limit:
            stack.clear()
            self.report({'WARNING'}, "Move2Grab: history step exceeds limit. Increase Undo Budget.")
        else:
            stack.append((cost, snap))
        other = self.redo_stack if stack is self.undo_stack else self.undo_stack
        used = sum(size for size, _ in self.undo_stack) + sum(size for size, _ in self.redo_stack)
        while used > limit:
            used -= (other if other else stack).pop(0)[0]

    def _travel_history(self, context, source, destination):
        if source:
            _, snap = source[-1]
            reverse = self._current_snapshot(snap)
            self._restore_snapshot(snap, context)
            source.pop()
            self._push_history(context, destination, reverse)

    def _step_mask(self, context, action):
        meshes = self._mask_meshes(context)
        self._sync_selection_weights(meshes)
        before = self._selection_snapshot(context, meshes)
        try:
            self._mask_edit(context, meshes, action)
            if self._current_snapshot(before) != before:
                self._record_edit(context, before)
        except Exception as error:
            self._restore_snapshot(before, context)
            self.report({'WARNING'}, "Selection step cancelled: " + str(error))

    def _reset_surface_cursor(self):
        self._surface_cursor_location = None
        self._surface_cursor_normal = None
        self._surface_cursor_tangent_x = None

    def _set_active_mode(self, context, mode, show_message=False):
        self.mode = mode
        props = context.scene.grab_brush_props
        props.mode = mode
        self.radius, self.strength, self.falloff = props.radius, props.strength, props.falloff
        self._reset_surface_cursor()
        if show_message:
            label = _brush_mode_label(mode)
            self._brush_status_message = f"{label} Brush"
            self._brush_status_message_until = time.time() + 1.2
            self.report({'INFO'}, self._brush_status_message)
            context.area.tag_redraw()

    def _begin_selection_pause(self, context):
        self._selection_pause = True
        self._selection_mouse_pending = {}
        self._selection_last_click = {}
        self._selection_held_keys = set()
        self._box_select_mode = False
        self.shift_held = False
        self.resize_mode = None
        self._apply_selection_colors(visible=True)
        context.area.header_text_set(
            "Move2Grab Selection Only | Native selection shortcuts | Tab: Selection pie | "
            "1/2/3: Vertex/Edge/Face | Resume shortcut: Selected Only brush | Esc: Exit")
        context.area.tag_redraw()

    def _end_selection_pause(self, context):
        self._sync_selection_weights(self._mask_meshes(context))
        self._selection_pause = False
        context.area.header_text_set(None)
        context.scene.grab_brush_props.selected_only = True
        self.selected_only = True
        self.shift_held = False
        self._apply_selection_colors(visible=True)
        self._reset_surface_cursor()
        context.area.tag_redraw()

    def _selection_mouse_event(self, context, event):
        if not (0 <= event.mouse_region_x < context.region.width
                and 0 <= event.mouse_region_y < context.region.height):
            return
        key = event.type
        now = time.monotonic()
        pos = (event.mouse_region_x, event.mouse_region_y)
        if event.value in {'PRESS', 'DOUBLE_CLICK'}:
            modifiers = (event.shift, event.ctrl, event.alt, event.oskey)
            last = self._selection_last_click.get(key)
            timeout = getattr(context.preferences.inputs, 'mouse_double_click_time', 350) / 1000.0
            double = (event.value == 'DOUBLE_CLICK' or
                      (last is not None and now - last[0] <= timeout
                       and math.hypot(pos[0] - last[1][0], pos[1] - last[1][1]) <= 5
                       and modifiers == last[2]))
            state = self._selection_mouse_pending.get(key)
            # Some event streams emit a native DOUBLE_CLICK after PRESS.
            if event.value == 'DOUBLE_CLICK' and state and state['double_handled']:
                return
            handled = False
            if double:
                handled = _selection_keymap_dispatch(context, event, 'DOUBLE_CLICK', self._selection_held_keys)
            double_handled = handled
            if not handled:
                if event.value == 'DOUBLE_CLICK' and state and state['handled']:
                    return
                handled = _selection_keymap_dispatch(context, event, 'PRESS', self._selection_held_keys)
            self._selection_mouse_pending[key] = dict(pos=pos, handled=handled,
                                                     double_handled=double_handled)
            self._selection_last_click[key] = None if double else (now, pos, modifiers)
        elif event.value in {'RELEASE', 'CLICK'}:
            state = self._selection_mouse_pending.pop(key, None)
            if state is None or state['handled']:
                return
            if math.hypot(pos[0] - state['pos'][0], pos[1] - state['pos'][1]) > 5:
                return
            if _selection_keymap_dispatch(context, event, 'CLICK', self._selection_held_keys):
                return
            if _selection_keymap_dispatch(context, event, 'RELEASE', self._selection_held_keys):
                return
            # Plain click fallback only. Modifier gestures keep their native
            # keymap meaning instead of being reinterpreted as deselection.
            if key == 'LEFTMOUSE' and not (event.ctrl or event.alt or event.oskey):
                bpy.ops.view3d.select('INVOKE_DEFAULT', location=pos,
                                     toggle=event.shift, deselect_all=not event.shift)

    def _selection_pause_modal(self, context, event):
        # Keep ownership of the viewport: never pass editing events through to
        # Blender's active transform tool, gizmos or ordinary mesh keymaps.
        if _shortcut_matches(context, event, 'object.grab_brush_select_resume'):
            self.mouse_pos = (event.mouse_region_x, event.mouse_region_y)
            self._end_selection_pause(context)
            return {'RUNNING_MODAL'}
        if event.type == 'ESC' and event.value == 'PRESS':
            self._finish(context)
            return {'FINISHED'}
        if event.value == 'PRESS':
            self._selection_held_keys.add(event.type)
        elif event.value == 'RELEASE':
            self._selection_held_keys.discard(event.type)
        if event.type in {'LEFTMOUSE', 'RIGHTMOUSE'}:
            self._selection_mouse_event(context, event)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if (event.type == 'TAB' and event.value == 'PRESS'
                and not (event.ctrl or event.shift or event.alt or event.oskey)):
            bpy.ops.wm.call_menu_pie('INVOKE_DEFAULT', name='VIEW3D_MT_PIE_grab_brush_selection')
            return {'RUNNING_MODAL'}
        if event.value != 'PRESS' or getattr(event, 'is_repeat', False):
            return {'RUNNING_MODAL'}
        if _selection_keymap_dispatch(context, event, held_keys=self._selection_held_keys):
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'MIDDLEMOUSE':
            if event.shift:
                bpy.ops.view3d.move('INVOKE_DEFAULT')
            elif event.ctrl:
                bpy.ops.view3d.zoom('INVOKE_DEFAULT')
            else:
                bpy.ops.view3d.rotate('INVOKE_DEFAULT')
        elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            bpy.ops.view3d.zoom('EXEC_DEFAULT', delta=1 if event.type == 'WHEELUPMOUSE' else -1)
        elif not event.ctrl and not event.oskey:
            if event.type == 'A':
                bpy.ops.mesh.select_all(action='DESELECT' if event.alt else 'SELECT')
            elif not event.alt and not event.shift:
                if event.type in {'ONE', 'TWO', 'THREE'}:
                    bpy.ops.mesh.select_mode(type={'ONE': 'VERT', 'TWO': 'EDGE', 'THREE': 'FACE'}[event.type])
                elif event.type == 'B':
                    bpy.ops.view3d.select_box('INVOKE_DEFAULT')
                elif event.type == 'C':
                    bpy.ops.view3d.select_circle('INVOKE_DEFAULT')
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    # ── Modal loop ──
    def cancel(self, context):
        self._finish(context)

    def modal(self, context, event):
        try:
            if context.mode != 'EDIT_MESH' or context.active_object != self.obj:
                self._finish(context)
                return {'FINISHED'}
            return self._modal_brush(context, event)
        except Exception:
            self._finish(context)
            raise

    def _modal_brush(self, context, event):
        if getattr(self, '_exit_requested', False):
            return {'FINISHED'}
        # Native selection consumes events until it finishes. Commit its change
        # before handling the next event, including an immediate Ctrl+Z.
        if self._box_select_mode:
            self._box_select_mode = False
            before = self._selection_before
            self._selection_before = None
            self._sync_selection_weights(self._mask_meshes(context))
            if before is not None and self._current_snapshot(before) != before:
                self._record_edit(context, before)
            self.mouse_pos = (event.mouse_region_x, event.mouse_region_y)
        if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            self._mask_gesture = None
        if self._mask_gesture is not None:
            return self._mask_gesture_modal(context, event)
        if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            if self.is_grabbing and (self.grabbed_verts or self.mode == 'PROJECT' or self._smooth_initialized):
                self._record_edit(context, self.pre_stroke_snap)
            self.is_grabbing = False
            self._finish(context)
            return {'FINISHED'}
        if self._selection_pause:
            return self._selection_pause_modal(context, event)
        if (not self.is_grabbing and
                _shortcut_matches(context, event, 'object.grab_brush_select_pause')):
            self._begin_selection_pause(context)
            return {'RUNNING_MODAL'}
        if (not self.is_grabbing and
                _shortcut_matches(context, event, 'object.grab_brush_selected_start')):
            context.scene.grab_brush_props.selected_only = True
            self.selected_only = True
            self._apply_selection_colors(visible=True)
            return {'RUNNING_MODAL'}
        context.area.tag_redraw()

        # Sync adjustable parameters from props (updated by pie menu / popup operators)
        if not self.is_grabbing and self.resize_mode is None:
            self._topology_vertices = None
            try:
                _sp = context.scene.grab_brush_props
                self.radius = _normalize_radius_value(_sp.radius)
                self.strength = _normalize_strength_value(_sp.strength)
                self.falloff = _sp.falloff
                self.selected_only = _sp.selected_only
                if _sp.mode != self.mode:
                    self._set_active_mode(context, _sp.mode)
            except Exception:
                pass

        # Radius adjust mode
        if self.resize_mode == 'RADIUS':
            if event.type == 'MOUSEMOVE':
                dx = event.mouse_region_x - self.resize_init_mouse[0]
                self.radius = _normalize_radius_value(self.resize_init_value + int(dx * 0.5))
                context.scene.grab_brush_props.radius = self.radius
            elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                self.resize_mode = None
            elif event.type in {'RIGHTMOUSE', 'ESC'}:
                self.radius = self.resize_init_value
                context.scene.grab_brush_props.radius = self.radius
                self.resize_mode = None
            return {'RUNNING_MODAL'}

        if event.type == 'MOUSEMOVE':
            self.mouse_pos = (event.mouse_region_x, event.mouse_region_y)
            if self.is_grabbing:
                self._mask_overlay_batch = None
                self.shift_held = event.shift
                if self.shift_held:
                    self._do_smooth(context, event)
                elif self.mode == 'PROJECT':
                    self._do_project(context, event)
                elif self.mode == 'RELAX':
                    self._do_relax(context, event)
                else:
                    self._do_grab(context, event)

        elif event.type in {'LEFT_SHIFT', 'RIGHT_SHIFT'}:
            self.shift_held = (event.value == 'PRESS')

        elif event.type == 'LEFTMOUSE':
            if event.value == 'PRESS':
                if ((event.ctrl or (event.alt and not event.shift))
                        and not event.oskey and not self.is_grabbing):
                    self._mask_gesture_begin(context, event)
                    return {'RUNNING_MODAL'}
                self.shift_held = event.shift
                self.is_grabbing = True
                self._start_grab(context, event)
            elif event.value == 'RELEASE':
                if self.is_grabbing and (self.grabbed_verts or self.mode == 'PROJECT' or self._smooth_initialized):
                    self._record_edit(context, self.pre_stroke_snap)
                self.is_grabbing = False
                self.shift_held = False
                self.grabbed_verts = []
                self.pre_stroke_snap = []
                self.grab_orig_co = {}
                self.grab_point_world = None
                self._topology_vertices = None

        elif (event.type in {'NUMPAD_PLUS', 'NUMPAD_MINUS', 'EQUAL', 'MINUS'}
              and event.value == 'PRESS' and event.ctrl and not event.alt
              and not event.oskey and not self.is_grabbing):
            self._step_mask(context, 'GROW' if event.type in {'NUMPAD_PLUS', 'EQUAL'} else 'SHRINK')
            return {'RUNNING_MODAL'}

        # Bracket keys adjust radius in 5px steps, including key repeat.
        elif (event.type in {'LEFT_BRACKET', 'RIGHT_BRACKET'} and event.value == 'PRESS'
              and not (event.ctrl or event.alt or event.oskey) and not self.is_grabbing):
            step = -5 if event.type == 'LEFT_BRACKET' else 5
            self.radius = _normalize_radius_value(self.radius + step)
            context.scene.grab_brush_props.radius = self.radius
            return {'RUNNING_MODAL'}

        # F: adjust radius
        elif event.type == 'F' and event.value == 'PRESS':
            self.resize_mode = 'RADIUS'
            self.resize_init_mouse = (event.mouse_region_x, event.mouse_region_y)
            self.resize_init_value = self.radius

        # S: toggle brush restriction while keeping selection visible.
        elif event.type == 'S' and event.value == 'PRESS':
            props = context.scene.grab_brush_props
            props.selected_only = not props.selected_only
            self._apply_selection_colors(visible=True)

        # 1 / 2 / 3 / 4: switch brush mode (only when not mid-stroke)
        elif event.type in {'ONE', 'TWO', 'THREE', 'FOUR'} and event.value == 'PRESS' and not self.is_grabbing:
            new_mode = {
                'ONE': 'GRAB',
                'TWO': 'GRAB_2D',
                'THREE': 'PROJECT',
                'FOUR': 'RELAX',
            }[event.type]
            self._set_active_mode(context, new_mode, show_message=True)

        # G: open full settings pie while keeping the brush alive
        elif event.type == 'G' and not event.ctrl and not event.shift and event.value == 'PRESS' and not event.is_repeat and not self.is_grabbing:
            bpy.ops.wm.call_menu_pie('INVOKE_DEFAULT', name="VIEW3D_MT_PIE_grab_brush")
            return {'RUNNING_MODAL'}

        # Tab: open Brushes sub-pie while brush is active
        elif event.type == 'TAB' and not event.ctrl and not event.shift and event.value == 'PRESS' and not self.is_grabbing:
            bpy.ops.wm.call_menu_pie('INVOKE_DEFAULT', name="VIEW3D_MT_PIE_grab_brush_modes")
            return {'RUNNING_MODAL'}

        elif (event.type in {'Z', 'T'} and event.value == 'PRESS' and not event.is_repeat
              and not (event.ctrl or event.shift or event.alt or event.oskey)):
            if event.type == 'Z':
                overlay = context.space_data.overlay
                overlay.show_overlays = not overlay.show_overlays
            elif not self.is_grabbing:
                settings = _topology_settings(context)
                settings.use_automasking_topology = not settings.use_automasking_topology
                self.report({'INFO'}, 'Topology Automasking: ' +
                            ('ON' if settings.use_automasking_topology else 'OFF'))
            context.area.tag_redraw()

        # Ctrl+Z: undo  |  Ctrl+Shift+Z: redo
        elif event.type == 'Z' and event.ctrl and event.value == 'PRESS':
            if not self.is_grabbing:
                if event.shift:
                    self._internal_redo(context)
                else:
                    self._internal_undo(context)

        # C: invoke box select, then automatically resume the brush
        elif event.type == 'C' and event.value == 'PRESS' and not self.is_grabbing:
            self._selection_before = self._selection_snapshot(context)
            self._box_select_mode = True
            bpy.ops.view3d.select_box('INVOKE_DEFAULT')
            return {'RUNNING_MODAL'}

        # pass through viewport navigation
        elif event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            return {'PASS_THROUGH'}

        # exit
        elif event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            self._finish(context)
            return {'FINISHED'}

        return {'RUNNING_MODAL'}

    # ── Get bmesh ──
    def _get_bmesh(self):
        if self.in_edit_mode:
            bm = bmesh.from_edit_mesh(self.mesh)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            return bm
        return None

    def _affected_vertex_indices(self):
        indices = []
        seen = set()
        for idx, _ in self.grabbed_verts:
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
        for _, pairs in self.mirror_groups:
            for _, m_idx, _ in pairs:
                if m_idx not in seen:
                    seen.add(m_idx)
                    indices.append(m_idx)
        return indices

    # ── Collect selected vertex indices ──
    def _get_selected_indices(self, bm):
        if bm is None:
            return None
        visible = {v.index for v in bm.verts if not v.hide}
        topology = getattr(self, '_topology_vertices', None)
        if topology is not None:
            visible.intersection_update(topology)
        if not self.selected_only:
            return visible

        ts = bpy.context.tool_settings
        selected = set()

        if ts.mesh_select_mode[0]:      # Vertex Mode
            for v in bm.verts:
                if v.select:
                    selected.add(v.index)
        elif ts.mesh_select_mode[1]:    # Edge Mode
            for e in bm.edges:
                if e.select:
                    selected.add(e.verts[0].index)
                    selected.add(e.verts[1].index)
        elif ts.mesh_select_mode[2]:    # Face Mode
            for f in bm.faces:
                if f.select:
                    for v in f.verts:
                        selected.add(v.index)

        return selected & visible

    # ── Snapshot: save vertex positions before stroke ──
    def _take_snapshot(self):
        snap = []
        seen = set()

        all_indices = [idx for idx, _ in self.grabbed_verts]
        for _, pairs in self.mirror_groups:
            for p_idx, m_idx, _ in pairs:
                all_indices.append(m_idx)

        bm = self._get_bmesh()
        if bm is not None:
            for idx in all_indices:
                if idx not in seen:
                    seen.add(idx)
                    snap.append((idx, bm.verts[idx].co.copy()))
        else:
            for idx in all_indices:
                if idx not in seen:
                    seen.add(idx)
                    snap.append((idx, Vector(self.mesh.vertices[idx].co)))
        return snap

    def _selection_snapshot(self, context=None, meshes=None):
        if context is None:
            context = bpy.context
        if meshes is None:
            meshes = [obj.data for obj in context.objects_in_mode_unique_data
                      if obj.type == 'MESH']
        states = []
        for mesh in meshes:
            bm = bmesh.from_edit_mesh(mesh)
            elements = (bm.verts, bm.edges, bm.faces)
            # Keep one byte per flag and match BMesh's 32-bit weight precision.
            # Only selection history needs element indices, not a full lookup.
            for group in elements:
                group.index_update()
            kinds = {bmesh.types.BMVert: 0, bmesh.types.BMEdge: 1, bmesh.types.BMFace: 2}
            flags = tuple(bytes(elem.select for elem in group) for group in elements)
            history = []
            for elem in bm.select_history:
                history.append((kinds[type(elem)], elem.index))
            history = tuple(history)
            active = bm.faces.active.index if bm.faces.active is not None else None
            layer = bm.verts.layers.float.get(SELECTION_WEIGHT_LAYER)
            weights = array('f', (v[layer] for v in bm.verts)) if layer is not None else None
            hidden = tuple(bytes(item.hide for item in group) for group in elements)
            states.append((mesh, flags, history, active, weights, hidden))
        memory = getattr(self, '_hidden_selection', {})
        return {'kind': 'selection', 'states': states,
                'hidden_selection': {m: [dict(group) for group in memory[m]] for m in meshes if m in memory},
                'select_mode': tuple(context.tool_settings.mesh_select_mode)}

    # ── Shared restore helper ──
    def _restore_snapshot(self, snap, context):
        self._mask_overlay_batch = None
        if isinstance(snap, dict) and snap.get('kind') == 'selection':
            context.tool_settings.mesh_select_mode = snap['select_mode']
            self._mask_overlay_batch = None
            self._hidden_selection = {m: [dict(group) for group in groups]
                                      for m, groups in snap.get('hidden_selection', {}).items()}
            for mesh, flags, history, active, weights, hidden in snap['states']:
                bm = bmesh.from_edit_mesh(mesh)
                bm.select_mode = {name for name, enabled in
                                  zip(('VERT', 'EDGE', 'FACE'), snap['select_mode']) if enabled}
                elements = (bm.verts, bm.edges, bm.faces)
                for group in elements:
                    for item in group:
                        item.hide = False
                layer = bm.verts.layers.float.get(SELECTION_WEIGHT_LAYER)
                if weights is None:
                    if layer is not None:
                        bm.verts.layers.float.remove(layer)
                else:
                    if layer is None:
                        layer = bm.verts.layers.float.new(SELECTION_WEIGHT_LAYER)
                    for v, weight in zip(bm.verts, weights):
                        v[layer] = weight
                bm.select_history.clear()
                # Setting a face/edge flag can affect its vertices; restore
                # lower-dimensional flags last to recover the exact selection.
                for group, selected in reversed(list(zip(elements, flags))):
                    group.ensure_lookup_table()
                    for elem, state in zip(group, selected):
                        elem.select = bool(state)
                for group, flags_hidden in zip(elements, hidden):
                    for item, is_hidden in zip(group, flags_hidden):
                        item.hide = bool(is_hidden)
                for kind, index in history:
                    if index < len(elements[kind]) and elements[kind][index].select:
                        bm.select_history.add(elements[kind][index])
                bm.faces.active = (bm.faces[active] if active is not None
                                   and active < len(bm.faces) else None)
                bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
            context.area.tag_redraw()
            return
        bm = self._get_bmesh()
        if bm is not None:
            for idx, co in snap:
                if idx < len(bm.verts):
                    bm.verts[idx].co = co.copy()
            bmesh.update_edit_mesh(self.mesh)
        else:
            for idx, co in snap:
                if idx < len(self.mesh.vertices):
                    self.mesh.vertices[idx].co = co.copy()
            self.mesh.update()
        context.area.tag_redraw()

    def _current_snapshot(self, snap):
        """Return current positions of the same vertices stored in snap."""
        if isinstance(snap, dict) and snap.get('kind') == 'selection':
            return self._selection_snapshot(meshes=[state[0] for state in snap['states']])
        bm = self._get_bmesh()
        current = []
        if bm is not None:
            for idx, _ in snap:
                if idx < len(bm.verts):
                    current.append((idx, bm.verts[idx].co.copy()))
        else:
            for idx, _ in snap:
                if idx < len(self.mesh.vertices):
                    current.append((idx, Vector(self.mesh.vertices[idx].co)))
        return current

    # ── Internal undo: restore last stroke ──
    def _internal_undo(self, context):
        self._travel_history(context, self.undo_stack, self.redo_stack)

    def _internal_redo(self, context):
        self._travel_history(context, self.redo_stack, self.undo_stack)

    # ── Start grab: collect vertices from the active object ──
    # The raycast may land on ANY visible mesh to determine the grab point,
    # but only the active object's vertices are ever collected or moved.
    def _start_grab(self, context, event):
        self._smooth_initialized = False
        props = context.scene.grab_brush_props
        self._sculpt_symmetry = props.sculpt_symmetry
        self._sculpt_signs = self._stroke_symmetry_signs(props)
        self.mirror_tolerance = props.symmetry_tolerance

        region = context.region
        rv3d = context.region_data
        mouse_co = (event.mouse_region_x, event.mouse_region_y)

        # Save grab origin for absolute displacement
        self.grab_origin_2d = mouse_co

        if self.in_edit_mode:
            bmesh.update_edit_mesh(self.mesh)

        bm = self._get_bmesh()
        self._begin_topology_mask(context, bm, mouse_co)
        self._refresh_selection_weights(bm)
        allowed = self._get_selected_indices(bm)
        self.grabbed_verts = []

        # ── Project brush: just save a full snapshot, no vertex collection ──
        if self.mode == 'PROJECT':
            snap = []
            if bm is not None:
                for v in bm.verts:
                    snap.append((v.index, v.co.copy()))
            else:
                for i, v in enumerate(self.mesh.vertices):
                    snap.append((i, Vector(v.co)))
            self.pre_stroke_snap = snap
            self.last_mouse = mouse_co
            self.mirror_groups = []
            return

        if self._sculpt_symmetry:
            self._start_sculpt_symmetry(context, mouse_co, bm, allowed)
            return

        if self.mode in ('GRAB_2D', 'RELAX'):
            # ── Grab 2D / Relax: collect by screen pixel distance ──
            mx, my = mouse_co
            first_world = None

            if bm is not None:
                for v in bm.verts:
                    if allowed is not None and v.index not in allowed:
                        continue
                    v_world = self.obj.matrix_world @ v.co
                    v_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, v_world)
                    if v_2d is None:
                        continue
                    dist_px = math.sqrt((v_2d[0] - mx) ** 2 + (v_2d[1] - my) ** 2)
                    if dist_px <= self.radius:
                        t = dist_px / self.radius
                        self.grabbed_verts.append((v.index, self._calc_falloff(t) * self._selection_weight(v.index)))
                        if first_world is None:
                            first_world = v_world.copy()
            else:
                for i, v in enumerate(self.mesh.vertices):
                    v_world = self.obj.matrix_world @ Vector(v.co)
                    v_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, v_world)
                    if v_2d is None:
                        continue
                    dist_px = math.sqrt((v_2d[0] - mx) ** 2 + (v_2d[1] - my) ** 2)
                    if dist_px <= self.radius:
                        t = dist_px / self.radius
                        self.grabbed_verts.append((i, self._calc_falloff(t) * self._selection_weight(i)))
                        if first_world is None:
                            first_world = v_world.copy()

            if not self.grabbed_verts:
                self.is_grabbing = False
                return

            self.grab_point_world = first_world

        else:
            # ── Grab (3D): raycast on ANY visible mesh to get the grab point,
            #               but collect vertices from the active object only. ──
            origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse_co)
            direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse_co)

            result, location, normal, index, obj_hit, matrix = context.scene.ray_cast(
                context.view_layer.depsgraph, origin, direction
            )

            # Accept a hit on ANY mesh object — not just the active one
            if not result or not (obj_hit and obj_hit.type == 'MESH'):
                self.is_grabbing = False
                return

            self.grab_point_world = location.copy()
            self.grab_point_world_original = location.copy()
            world_r = self._pixel_to_world_radius(context, location)

            # Collect vertices from self.obj (the active object) only
            if bm is not None:
                for v in bm.verts:
                    if allowed is not None and v.index not in allowed:
                        continue
                    world_co = self.obj.matrix_world @ v.co
                    dist = (world_co - location).length
                    if dist <= world_r:
                        t = dist / world_r
                        self.grabbed_verts.append((v.index, self._calc_falloff(t) * self._selection_weight(v.index)))
            else:
                for i, v in enumerate(self.mesh.vertices):
                    world_co = self.obj.matrix_world @ Vector(v.co)
                    dist = (world_co - location).length
                    if dist <= world_r:
                        t = dist / world_r
                        self.grabbed_verts.append((i, self._calc_falloff(t) * self._selection_weight(i)))

            if not self.grabbed_verts:
                self.is_grabbing = False
                return

        self.mirror_groups = self._collect_mirror_groups(bm, allowed)
        self.last_mouse = mouse_co
        self._build_neighbor_map()
        self.pre_stroke_snap = self._take_snapshot()
        # Dict for O(1) lookup of original positions in _do_grab (absolute displacement)
        self.grab_orig_co = {} if isinstance(self.pre_stroke_snap, dict) else {idx: co for idx, co in self.pre_stroke_snap}

    @staticmethod
    def _reflect(co, sign):
        return Vector((co[0] * sign[0], co[1] * sign[1], co[2] * sign[2]))

    def _stroke_symmetry_signs(self, props):
        from itertools import product
        return list(product(*[(-1.0, 1.0) if enabled else (1.0,)
                              for enabled in (props.symmetry_x, props.symmetry_y, props.symmetry_z)]))

    def _symmetry_brush_samples(self, context, mouse, bm, allowed, center=None, radius=None):
        # Reflect each candidate into the original brush's space. This tests
        # independent brush volumes, without assuming matching vertex pairs.
        samples = {}
        vertices = bm.verts if bm is not None else self.mesh.vertices
        for v in vertices:
            if v.hide or (allowed is not None and v.index not in allowed):
                continue
            hits = []
            for sign in self._sculpt_signs:
                reflected_world = self.obj.matrix_world @ self._reflect(v.co, sign)
                if center is not None:
                    distance = (reflected_world - center).length
                    limit = radius
                else:
                    screen = view3d_utils.location_3d_to_region_2d(
                        context.region, context.region_data, reflected_world)
                    if screen is None:
                        continue
                    distance = math.hypot(screen[0] - mouse[0], screen[1] - mouse[1])
                    limit = self.radius
                if limit > 0 and distance <= limit:
                    weight = self._calc_falloff(distance / limit) * self._selection_weight(v.index)
                    if weight > 0:
                        hits.append((sign, weight, reflected_world.copy()))
            if hits:
                samples[v.index] = hits
        return samples

    @staticmethod
    def _blend_symmetry_deltas(deltas):
        # Blend overlaps once, avoiding multiplied strength at symmetry planes.
        total = Vector((0.0, 0.0, 0.0))
        weight_sum = 0.0
        peak = 0.0
        for delta, weight in deltas:
            total += delta * weight
            weight_sum += weight
            peak = max(peak, weight)
        return total * (peak / weight_sum) if weight_sum else total

    def _start_sculpt_symmetry(self, context, mouse, bm, allowed):
        center = None
        radius = None
        if self.mode == 'GRAB':
            origin = view3d_utils.region_2d_to_origin_3d(context.region, context.region_data, mouse)
            direction = view3d_utils.region_2d_to_vector_3d(context.region, context.region_data, mouse)
            hit, center, _, _, obj_hit, _ = context.scene.ray_cast(
                context.view_layer.depsgraph, origin, direction)
            if not hit or obj_hit is None or obj_hit.type != 'MESH':
                self.is_grabbing = False
                return
            self.grab_point_world_original = center.copy()
            radius = self._pixel_to_world_radius(context, center)
        self._sculpt_samples = self._symmetry_brush_samples(context, mouse, bm, allowed, center, radius)
        self.grabbed_verts = [(idx, max(hit[1] for hit in hits))
                              for idx, hits in self._sculpt_samples.items()]
        self.mirror_groups = []
        if not self.grabbed_verts:
            self.is_grabbing = False
            return
        first = next(iter(self._sculpt_samples.values()))[0][2]
        self.grab_point_world = center.copy() if center is not None else first.copy()
        self.last_mouse = mouse
        self._build_neighbor_map()
        self.pre_stroke_snap = self._take_snapshot()
        self.grab_orig_co = dict(self.pre_stroke_snap)

    def _do_sculpt_grab(self, context, mouse):
        bm = self._get_bmesh()
        inv = self.obj.matrix_world.inverted().to_3x3()
        region, rv3d = context.region, context.region_data
        delta = None
        if self.mode == 'GRAB':
            start = view3d_utils.region_2d_to_location_3d(region, rv3d, self.grab_origin_2d, self.grab_point_world_original)
            current = view3d_utils.region_2d_to_location_3d(region, rv3d, mouse, self.grab_point_world_original)
            delta = inv @ (current - start)
        dx, dy = mouse[0] - self.grab_origin_2d[0], mouse[1] - self.grab_origin_2d[1]
        for idx, hits in self._sculpt_samples.items():
            deltas = []
            for sign, weight, reflected_world in hits:
                if delta is None:
                    screen = view3d_utils.location_3d_to_region_2d(region, rv3d, reflected_world)
                    if screen is None:
                        continue
                    base = view3d_utils.region_2d_to_location_3d(region, rv3d, screen, reflected_world)
                    end = view3d_utils.region_2d_to_location_3d(region, rv3d, (screen[0] + dx, screen[1] + dy), reflected_world)
                    local_delta = inv @ (end - base)
                else:
                    local_delta = delta
                deltas.append((self._reflect(local_delta, sign), weight))
            co = self.grab_orig_co[idx] + self._blend_symmetry_deltas(deltas) * self.strength
            if bm is not None:
                bm.verts[idx].co = co
            else:
                self.mesh.vertices[idx].co = co
        if bm is not None:
            bmesh.update_edit_mesh(self.mesh)
        else:
            self.mesh.update()

    def _grab_mouse_position(self, mouse_co):
        # A continuous 2px dead zone absorbs contact jitter without snapping
        # to the full displacement when the pointer crosses the threshold.
        ox, oy = self.grab_origin_2d
        dx, dy = mouse_co[0] - ox, mouse_co[1] - oy
        distance = math.hypot(dx, dy)
        if distance <= 2.0:
            return (ox, oy)
        factor = (distance - 2.0) / distance
        return (ox + dx * factor, oy + dy * factor)

    # ── Do grab ──
    def _do_grab(self, context, event):
        if not self.grabbed_verts or self.grab_point_world is None:
            return

        region = context.region
        rv3d = context.region_data
        mouse_co = self._grab_mouse_position((event.mouse_region_x, event.mouse_region_y))
        self.last_mouse = mouse_co
        if self._sculpt_symmetry:
            self._do_sculpt_grab(context, mouse_co)
            return

        bm = self._get_bmesh()
        mat_world = self.obj.matrix_world
        mat_inv_rot = self.obj.matrix_world.inverted().to_3x3()

        if self.mode == 'GRAB':
            # ── Grab (3D): absolute displacement from the original grab point ──
            # Project current mouse position to 3D at the original grab depth.
            # Using the fixed origin avoids depth drift that accumulates with
            # incremental per-frame deltas.
            curr_3d = view3d_utils.region_2d_to_location_3d(
                region, rv3d, mouse_co, self.grab_point_world_original
            )
            if curr_3d is None:
                return

            # Compare two screen projections at the same depth, rather than
            # subtracting the raycast hit from a screen-projected position.
            start_3d = view3d_utils.region_2d_to_location_3d(
                region, rv3d, self.grab_origin_2d, self.grab_point_world_original
            )
            if start_3d is None:
                return
            total_delta_world = (curr_3d - start_3d) * self.strength
            self.grab_point_world = curr_3d.copy()
            delta_local = mat_inv_rot @ total_delta_world

            if bm is not None:
                for idx, weight in self.grabbed_verts:
                    orig = self.grab_orig_co.get(idx)
                    if orig is not None:
                        bm.verts[idx].co = orig + delta_local * weight
                for sign_vec, pairs in self.mirror_groups:
                    md = Vector((
                        delta_local.x * sign_vec.x,
                        delta_local.y * sign_vec.y,
                        delta_local.z * sign_vec.z,
                    ))
                    for p_idx, m_idx, weight in pairs:
                        orig = self.grab_orig_co.get(m_idx)
                        if orig is not None:
                            bm.verts[m_idx].co = orig + md * weight
                bmesh.update_edit_mesh(self.mesh)
            else:
                for idx, weight in self.grabbed_verts:
                    orig = self.grab_orig_co.get(idx)
                    if orig is not None:
                        self.mesh.vertices[idx].co = orig + delta_local * weight
                for sign_vec, pairs in self.mirror_groups:
                    md = Vector((
                        delta_local.x * sign_vec.x,
                        delta_local.y * sign_vec.y,
                        delta_local.z * sign_vec.z,
                    ))
                    for p_idx, m_idx, weight in pairs:
                        orig = self.grab_orig_co.get(m_idx)
                        if orig is not None:
                            self.mesh.vertices[m_idx].co = orig + md * weight
                self.mesh.update()

        elif self.mode == 'GRAB_2D':
            # ── Grab 2D: absolute screen-space displacement from original positions ──
            total_dx = mouse_co[0] - self.grab_origin_2d[0]
            total_dy = mouse_co[1] - self.grab_origin_2d[1]

            if bm is not None:
                vert_deltas = {}
                for idx, weight in self.grabbed_verts:
                    orig_local = self.grab_orig_co.get(idx)
                    if orig_local is None:
                        continue
                    orig_world = mat_world @ orig_local
                    orig_v_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, orig_world)
                    if orig_v_2d is None:
                        continue
                    new_2d = (orig_v_2d[0] + total_dx * weight * self.strength,
                              orig_v_2d[1] + total_dy * weight * self.strength)
                    new_world = view3d_utils.region_2d_to_location_3d(region, rv3d, new_2d, orig_world)
                    if new_world is None:
                        continue
                    base_world = view3d_utils.region_2d_to_location_3d(
                        region, rv3d, orig_v_2d, orig_world)
                    if base_world is None:
                        continue
                    d_local = mat_inv_rot @ (new_world - base_world)
                    bm.verts[idx].co = orig_local + d_local
                    vert_deltas[idx] = d_local
                for sign_vec, pairs in self.mirror_groups:
                    for p_idx, m_idx, weight in pairs:
                        if p_idx not in vert_deltas:
                            continue
                        pd = vert_deltas[p_idx]
                        if self._stroke_selection_weights is not None:
                            source = self._selection_weight(p_idx)
                            pd = pd * (self._selection_weight(m_idx) / source if source > 0 else 0.0)
                        orig_m = self.grab_orig_co.get(m_idx)
                        if orig_m is not None:
                            bm.verts[m_idx].co = orig_m + Vector((
                                pd.x * sign_vec.x, pd.y * sign_vec.y, pd.z * sign_vec.z
                            ))
                bmesh.update_edit_mesh(self.mesh)
            else:
                vert_deltas = {}
                for idx, weight in self.grabbed_verts:
                    orig_local = self.grab_orig_co.get(idx)
                    if orig_local is None:
                        continue
                    orig_local = Vector(orig_local)
                    orig_world = mat_world @ orig_local
                    orig_v_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, orig_world)
                    if orig_v_2d is None:
                        continue
                    new_2d = (orig_v_2d[0] + total_dx * weight * self.strength,
                              orig_v_2d[1] + total_dy * weight * self.strength)
                    new_world = view3d_utils.region_2d_to_location_3d(region, rv3d, new_2d, orig_world)
                    if new_world is None:
                        continue
                    base_world = view3d_utils.region_2d_to_location_3d(
                        region, rv3d, orig_v_2d, orig_world)
                    if base_world is None:
                        continue
                    d_local = mat_inv_rot @ (new_world - base_world)
                    self.mesh.vertices[idx].co = orig_local + d_local
                    vert_deltas[idx] = d_local
                for sign_vec, pairs in self.mirror_groups:
                    for p_idx, m_idx, weight in pairs:
                        if p_idx not in vert_deltas:
                            continue
                        pd = vert_deltas[p_idx]
                        if self._stroke_selection_weights is not None:
                            source = self._selection_weight(p_idx)
                            pd = pd * (self._selection_weight(m_idx) / source if source > 0 else 0.0)
                        orig_m = self.grab_orig_co.get(m_idx)
                        if orig_m is not None:
                            self.mesh.vertices[m_idx].co = Vector(orig_m) + Vector((
                                pd.x * sign_vec.x, pd.y * sign_vec.y, pd.z * sign_vec.z
                            ))
                self.mesh.update()

    # ── Project brush: raycast each vertex onto another mesh surface ──
    def _do_project(self, context, event):
        region   = context.region
        rv3d     = context.region_data
        mouse_co = (event.mouse_region_x, event.mouse_region_y)
        mx, my   = mouse_co
        self.last_mouse = mouse_co

        bm         = self._get_bmesh()
        mat_world  = self.obj.matrix_world
        mat_inv    = mat_world.inverted()
        depsgraph  = context.evaluated_depsgraph_get()

        self._refresh_selection_weights(bm)
        allowed = self._get_selected_indices(bm)

        # Collect evaluated target objects once per call (skip self.obj entirely)
        targets = [
            obj.evaluated_get(depsgraph)
            for obj in context.visible_objects
            if obj is not self.obj and obj.type == 'MESH'
        ]
        if not targets:
            return

        def project_vertex(v_world, direction_override=None):
            """
            Project v_world along the view axis onto the nearest target mesh.
            Uses per-object ray_cast so self.obj never blocks the ray.
            Tries both forward and backward view directions so distance
            between the meshes doesn't matter.
            """
            v_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, v_world)
            if v_2d is None:
                return None

            direction = (direction_override.copy() if direction_override is not None
                         else view3d_utils.region_2d_to_vector_3d(region, rv3d, v_2d))
            direction.normalize()

            best_hit  = None
            best_dist = float('inf')

            for ray_dir in (direction, -direction):
                for t_obj in targets:
                    t_inv      = t_obj.matrix_world.inverted()
                    local_orig = t_inv @ v_world
                    local_dir  = (t_inv.to_3x3() @ ray_dir).normalized()

                    hit, loc, _, _ = t_obj.ray_cast(local_orig, local_dir)
                    if hit:
                        hit_world = t_obj.matrix_world @ loc
                        dist = (hit_world - v_world).length
                        if dist < best_dist:
                            best_dist = dist
                            best_hit  = hit_world

            return best_hit

        if self._sculpt_symmetry:
            samples = self._symmetry_brush_samples(context, mouse_co, bm, allowed)
            vertices = bm.verts if bm is not None else self.mesh.vertices
            changes = {}
            for idx, hits in samples.items():
                co = vertices[idx].co.copy()
                v_world = mat_world @ co
                deltas = []
                for sign, weight, reflected_world in hits:
                    screen = view3d_utils.location_3d_to_region_2d(region, rv3d, reflected_world)
                    if screen is None:
                        continue
                    ray = view3d_utils.region_2d_to_vector_3d(region, rv3d, screen)
                    mirrored_ray = mat_world.to_3x3() @ self._reflect(mat_inv.to_3x3() @ ray, sign)
                    hit_world = project_vertex(v_world, mirrored_ray)
                    if hit_world is not None:
                        deltas.append((mat_inv @ hit_world - co, weight))
                if deltas:
                    changes[idx] = co + self._blend_symmetry_deltas(deltas) * self.strength
            for idx, co in changes.items():
                vertices[idx].co = co
            if changes:
                if bm is not None:
                    bmesh.update_edit_mesh(self.mesh)
                else:
                    self.mesh.update()
            return

        changed = False

        if bm is not None:
            for v in bm.verts:
                if allowed is not None and v.index not in allowed:
                    continue
                v_world = mat_world @ v.co
                v_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, v_world)
                if v_2d is None:
                    continue
                dist_px = math.sqrt((v_2d[0] - mx) ** 2 + (v_2d[1] - my) ** 2)
                if dist_px > self.radius:
                    continue
                t      = dist_px / self.radius
                weight = self._calc_falloff(t) * self._selection_weight(v.index)
                hit_world = project_vertex(v_world)
                if hit_world is None:
                    continue
                hit_local = mat_inv @ hit_world
                v.co      = v.co.lerp(hit_local, weight * self.strength)
                changed   = True
            if changed:
                bmesh.update_edit_mesh(self.mesh)
        else:
            for i, v in enumerate(self.mesh.vertices):
                v_co    = Vector(v.co)
                v_world = mat_world @ v_co
                v_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, v_world)
                if v_2d is None:
                    continue
                dist_px = math.sqrt((v_2d[0] - mx) ** 2 + (v_2d[1] - my) ** 2)
                if dist_px > self.radius:
                    continue
                t      = dist_px / self.radius
                weight = self._calc_falloff(t) * self._selection_weight(v.index)
                hit_world = project_vertex(v_world)
                if hit_world is None:
                    continue
                hit_local = mat_inv @ hit_world
                self.mesh.vertices[i].co = v_co.lerp(hit_local, weight * self.strength)
                changed   = True
            if changed:
                self.mesh.update()

    # ── Build neighbor vertex map (for smooth brush) ──
    def _build_neighbor_map(self):
        self.neighbor_map = {}
        all_indices = [idx for idx, _ in self.grabbed_verts]
        for _, pairs in self.mirror_groups:
            for p_idx, m_idx, _ in pairs:
                all_indices.append(m_idx)

        bm = self._get_bmesh()
        if bm is not None:
            for idx in all_indices:
                if idx not in self.neighbor_map:
                    v = bm.verts[idx]
                    self.neighbor_map[idx] = [e.other_vert(v).index for e in v.link_edges]
        else:
            adj = {}
            for e in self.mesh.edges:
                a, b = e.vertices[0], e.vertices[1]
                adj.setdefault(a, []).append(b)
                adj.setdefault(b, []).append(a)
            for idx in all_indices:
                if idx not in self.neighbor_map:
                    self.neighbor_map[idx] = adj.get(idx, [])

    # ── Hard-surface feature-aware Smooth brush (Shift held) ─────────────────
    def _do_smooth(self, context, event):
        """
        Hard-surface / retopology smooth.

        Each frame raycasts to find the 3-D brush centre, then classifies
        every in-range vertex by the number of sharp / boundary edges it owns:

          >= 3 feature edges  ->  frozen          (hard corner, n-pole)
             2 feature edges  ->  1-D slide        (sharpens edge loops)
             1 feature edge   ->  tangent-plane    (won't cross boundary)
             0 feature edges  ->  bilateral Laplacian  (same-surface weight)
        """
        CREASE_COS = math.cos(math.radians(30))

        mouse_co = (event.mouse_region_x, event.mouse_region_y)
        self.last_mouse = mouse_co

        region = context.region
        rv3d   = context.region_data

        origin    = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse_co)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse_co)
        hit, location, _n, _i, _obj, _m = context.scene.ray_cast(
            context.view_layer.depsgraph, origin, direction
        )
        if not hit:
            return

        self._build_full_neighbor_map()

        bm      = self._get_bmesh()
        self._refresh_selection_weights(bm)
        allowed = self._get_selected_indices(bm)

        if not self._smooth_initialized:
            # Shift can be pressed halfway through a Grab or Project stroke.
            # Keep its original coordinates and add only missing vertices.
            saved = {i for i, _ in self.pre_stroke_snap}
            vertices = bm.verts if bm is not None else self.mesh.vertices
            self.pre_stroke_snap.extend((v.index, v.co.copy()) for v in vertices
                                        if v.index not in saved)
            self._smooth_initialized = True

        world_radius  = self._pixel_to_world_radius(context, location)
        smooth_factor = min(self.strength * 0.4, 1.0)
        mat_world     = self.obj.matrix_world
        symmetry_weights = None
        if self._sculpt_symmetry:
            samples = self._symmetry_brush_samples(context, mouse_co, bm, allowed, location, world_radius)
            symmetry_weights = {idx: max(hit[1] for hit in hits) for idx, hits in samples.items()}

        if bm is not None:
            in_range = []
            for v in bm.verts:
                if allowed is not None and v.index not in allowed:
                    continue
                if symmetry_weights is not None:
                    if v.index in symmetry_weights:
                        in_range.append((v, symmetry_weights[v.index]))
                    continue
                dist = (mat_world @ v.co - location).length
                if dist <= world_radius:
                    in_range.append((v, self._calc_falloff(dist / world_radius) * self._selection_weight(v.index)))

            if not in_range:
                return

            def is_feature(e):
                # Boundary (open edge)
                if len(e.link_faces) < 2:
                    return True
                # Edge explicitly marked as sharp in Blender
                if not e.smooth:
                    return True
                f0, f1 = e.link_faces[0], e.link_faces[1]
                # Sharp dihedral angle
                if f0.normal.dot(f1.normal) < CREASE_COS:
                    return True
                # Polygroup boundary — different material index = different group
                # (equivalent to ZBrush "Polish by Groups")
                if f0.material_index != f1.material_index:
                    return True
                return False

            def smooth_target(v):
                feat = [e for e in v.link_edges if is_feature(e)]
                nf   = len(feat)

                if nf >= 3:
                    # Hard corner / n-pole: freeze completely.
                    return None

                if nf == 2:
                    a = feat[0].other_vert(v).co
                    b = feat[1].other_vert(v).co
                    # 1-D Laplacian: move toward the midpoint of the two neighbours.
                    return (a + b) * 0.5

                # Tangential uniform Laplacian — matches ZBrush Smooth by Groups.
                #
                # 1. Average all edge-neighbours uniformly (no face-based or
                #    normal-weighted bias that would shear edge loops).
                # 2. Strip the surface-normal component from the displacement so
                #    the vertex slides on the surface rather than drifting into it.
                #
                # Uniform weights keep edge-loop lines straight and perpendicular;
                # tangential projection keeps geometry on-surface on curved meshes.
                edges = v.link_edges
                if not edges:
                    return None
                avg = Vector((0.0, 0.0, 0.0))
                for e in edges:
                    avg += e.other_vert(v).co
                avg /= len(edges)

                delta  = avg - v.co
                v_norm = v.normal
                if v_norm.length > 1e-6:
                    v_norm.normalize()
                    delta -= v_norm * v_norm.dot(delta) * 0.5

                if nf == 1:
                    # One feature edge: also remove the feature-direction component
                    # so the vertex won't slide across the boundary.
                    feat_dir = feat[0].other_vert(v).co - v.co
                    fd_len   = feat_dir.length
                    if fd_len > 1e-8:
                        feat_dir /= fd_len
                        delta -= feat_dir * feat_dir.dot(delta)

                return v.co + delta

            new_co = {}
            for v, weight in in_range:
                tgt = smooth_target(v)
                if tgt is None:
                    continue
                new_co[v.index] = v.co.lerp(tgt, smooth_factor * weight)

            for idx, co in new_co.items():
                bm.verts[idx].co = co
            bmesh.update_edit_mesh(self.mesh)

        else:
            # Object mode: plain Laplacian (no per-edge face normals available)
            in_range = []
            for i, v in enumerate(self.mesh.vertices):
                if symmetry_weights is not None:
                    if i in symmetry_weights:
                        in_range.append((i, symmetry_weights[i]))
                    continue
                dist = (mat_world @ Vector(v.co) - location).length
                if dist <= world_radius:
                    in_range.append((i, self._calc_falloff(dist / world_radius) * self._selection_weight(i)))

            if not in_range:
                return

            new_co = {}
            for idx, weight in in_range:
                nbrs = self._smooth_neighbor_map.get(idx, [])
                if not nbrs:
                    continue
                avg = Vector((0.0, 0.0, 0.0))
                for n in nbrs:
                    avg += Vector(self.mesh.vertices[n].co)
                avg /= len(nbrs)
                new_co[idx] = Vector(self.mesh.vertices[idx].co).lerp(
                    avg, smooth_factor * weight
                )

            for idx, co in new_co.items():
                self.mesh.vertices[idx].co = co
            self.mesh.update()

    def _build_full_neighbor_map(self):
        """Build an edge-neighbour map for every vertex (built once, reused)."""
        if self._smooth_neighbor_map is not None:
            return
        self._smooth_neighbor_map = {}
        bm = self._get_bmesh()
        if bm is not None:
            for v in bm.verts:
                self._smooth_neighbor_map[v.index] = [
                    e.other_vert(v).index for e in v.link_edges
                ]
        else:
            for e in self.mesh.edges:
                a, b = e.vertices[0], e.vertices[1]
                self._smooth_neighbor_map.setdefault(a, []).append(b)
                self._smooth_neighbor_map.setdefault(b, []).append(a)

    # ── Relax Slide brush: equalize edge lengths within brush radius ──
    def _do_relax(self, context, event):
        if not self.grabbed_verts:
            return

        mouse_co = (event.mouse_region_x, event.mouse_region_y)
        self.last_mouse = mouse_co

        relax_factor = min(self.strength * 0.3, 1.0)
        bm = self._get_bmesh()

        all_verts = list(self.grabbed_verts)
        for _, pairs in self.mirror_groups:
            for p_idx, m_idx, weight in pairs:
                all_verts.append((m_idx, weight))

        if bm is not None:
            new_positions = {}
            for idx, weight in all_verts:
                neighbors = self.neighbor_map.get(idx, [])
                if not neighbors:
                    continue
                v_co = bm.verts[idx].co
                avg_len = sum((bm.verts[n_idx].co - v_co).length for n_idx in neighbors) / len(neighbors)
                if avg_len < 1e-8:
                    continue
                target = Vector((0.0, 0.0, 0.0))
                for n_idx in neighbors:
                    diff = bm.verts[n_idx].co - v_co
                    d = diff.length
                    if d > 1e-8:
                        target += v_co + diff * (avg_len / d)
                    else:
                        target += v_co
                target /= len(neighbors)
                new_positions[idx] = v_co.lerp(target, relax_factor * weight)
            for idx, new_co in new_positions.items():
                bm.verts[idx].co = new_co
            bmesh.update_edit_mesh(self.mesh)
        else:
            new_positions = {}
            for idx, weight in all_verts:
                neighbors = self.neighbor_map.get(idx, [])
                if not neighbors:
                    continue
                v_co = Vector(self.mesh.vertices[idx].co)
                avg_len = sum((Vector(self.mesh.vertices[n_idx].co) - v_co).length for n_idx in neighbors) / len(neighbors)
                if avg_len < 1e-8:
                    continue
                target = Vector((0.0, 0.0, 0.0))
                for n_idx in neighbors:
                    n_co = Vector(self.mesh.vertices[n_idx].co)
                    diff = n_co - v_co
                    d = diff.length
                    if d > 1e-8:
                        target += v_co + diff * (avg_len / d)
                    else:
                        target += v_co
                target /= len(neighbors)
                new_positions[idx] = v_co.lerp(target, relax_factor * weight)
            for idx, new_co in new_positions.items():
                self.mesh.vertices[idx].co = new_co
            self.mesh.update()

    # ── Collect symmetry mirror vertices ──
    def _collect_mirror_groups(self, bm, allowed):
        from itertools import combinations
        from mathutils.kdtree import KDTree

        props = bpy.context.scene.grab_brush_props
        enabled_axes = [i for i, on in enumerate(
            (props.symmetry_x, props.symmetry_y, props.symmetry_z)) if on]
        if not enabled_axes or not self.grabbed_verts:
            return []

        # Share one local-space index across all axis combinations. Rebuild on
        # each stroke because coordinates, visibility and selection can change.
        # The caller's allowed set already includes visibility and topology.
        vertices = bm.verts if bm is not None else self.mesh.vertices
        topology = getattr(self, '_topology_vertices', None)
        weights = self._stroke_selection_weights if self.selected_only else None
        indices = allowed if allowed is not None else range(len(vertices))
        if not indices:
            return []
        tree = KDTree(len(indices))
        count = 0
        for idx in indices:
            v = vertices[idx]
            if v.hide or (topology is not None and idx not in topology):
                continue
            if self.selected_only and (not v.select or (weights is not None and weights[idx] <= 0)):
                continue
            tree.insert(v.co, idx)
            count += 1
        if not count:
            return []
        tree.balance()
        tol = self.mirror_tolerance

        def nearest(target, source_idx, used):
            # Usually a single candidate is closest. Resolve ties by original
            # index and skip partners already assigned within this reflection.
            hits = tree.find_n(target, min(2, count))
            if not hits or hits[0][2] >= tol:
                return None
            _, idx, distance = hits[0]
            if idx not in used and idx != source_idx and (len(hits) == 1 or distance < hits[1][2]):
                return idx
            return min(((d, i) for _, i, d in tree.find_range(target, tol)
                        if i != source_idx and i not in used and d < tol),
                       default=(tol, None))[1]

        groups = []
        for r in range(1, len(enabled_axes) + 1):
            for combo in combinations(enabled_axes, r):
                sign_vec = Vector(tuple(-1.0 if ax in combo else 1.0 for ax in range(3)))
                pairs = []
                seen_mirrors = set()
                for p_idx, p_weight in self.grabbed_verts:
                    if p_weight <= 0 or (allowed is not None and p_idx not in allowed):
                        continue
                    p_co = vertices[p_idx].co
                    if all(abs(p_co[ax]) <= tol * 0.5 for ax in combo):
                        continue
                    best_idx = nearest(self._reflect(p_co, sign_vec), p_idx, seen_mirrors)
                    if best_idx is None:
                        continue
                    weight = p_weight
                    if weights is not None:
                        source = weights[p_idx]
                        if source <= 0:
                            continue
                        weight *= weights[best_idx] / source
                    seen_mirrors.add(best_idx)
                    pairs.append((p_idx, best_idx, weight))
                if pairs:
                    groups.append((sign_vec, pairs))
        return groups

    # ── Falloff calculation ──
    def _calc_falloff(self, t):
        if self.falloff == 'SMOOTH':
            return 1.0 - t * t * (3.0 - 2.0 * t)
        elif self.falloff == 'SPHERE':
            return math.sqrt(max(0.0, 1.0 - t * t))
        elif self.falloff == 'ROOT':
            return math.sqrt(1.0 - t)
        elif self.falloff == 'LINEAR':
            return 1.0 - t
        elif self.falloff == 'CONSTANT':
            return 1.0
        return 1.0 - t * t * (3.0 - 2.0 * t)

    # ── Pixel radius → world radius ──
    def _pixel_to_world_radius(self, context, world_point):
        region = context.region
        rv3d = context.region_data
        p2d = view3d_utils.location_3d_to_region_2d(region, rv3d, world_point)
        if p2d is None:
            return 0.2
        e3d = view3d_utils.region_2d_to_location_3d(
            region, rv3d, (p2d[0] + self.radius, p2d[1]), world_point
        )
        if e3d is None:
            return 0.2
        return (e3d - world_point).length

    # ── Selection-color helpers ──────────────────────────────────────────────
    # These keys cover every "orange glow" element in both Object and Edit Mode.
    _HIGHLIGHT_KEYS = SELECTION_HIGHLIGHT_KEYS

    def _save_selection_colors(self):
        """Store the current theme selection colors so we can restore them exactly."""
        global _selection_highlight_saved_colors
        v3d = bpy.context.preferences.themes[0].view_3d
        self._saved_sel_colors = {}
        for key in self._HIGHLIGHT_KEYS:
            c = getattr(v3d, key, None)
            if c is not None:
                self._saved_sel_colors[key] = tuple(c)
        if _colors_are_visible(self._saved_sel_colors):
            _selection_highlight_saved_colors = dict(self._saved_sel_colors)

    def _apply_selection_colors(self, visible):
        """Show or hide only the selection highlight colors; everything else is unchanged."""
        v3d = bpy.context.preferences.themes[0].view_3d
        if visible:
            # Restore the exact values saved at brush start
            for key, color in self._saved_sel_colors.items():
                try:
                    setattr(v3d, key, color)
                except Exception:
                    pass
        else:
            # Zero out only the alpha of each selection color (RGB stays intact)
            for key in self._HIGHLIGHT_KEYS:
                c = getattr(v3d, key, None)
                if c is None:
                    continue
                try:
                    if len(c) == 4:
                        setattr(v3d, key, (c[0], c[1], c[2], 0.0))
                    # 3-component colors (rare): set to black at 0 intensity
                    elif len(c) == 3:
                        setattr(v3d, key, (0.0, 0.0, 0.0))
                except Exception:
                    pass

    # ────────────────────────────────────────────────────────────────────────
    def _finish(self, context):
        global _grab_brush_running, _active_grab_brush
        if getattr(self, '_exit_requested', False):
            return
        self._exit_requested = True
        self._mask_gesture = None
        self._mask_overlay_batch = None
        _clear_brush_draw_handlers(self)
        if getattr(self, '_selection_pause', False):
            self._selection_pause = False
            try:
                self._brush_area.header_text_set(None)
            except (ReferenceError, AttributeError, RuntimeError):
                pass
        _grab_brush_running = False
        if _active_grab_brush is self:
            _active_grab_brush = None
        try:
            if hasattr(self, '_saved_sel_colors'):
                self._apply_selection_colors(visible=True)
        except Exception:
            pass
        try:
            context.area.tag_redraw()
        except Exception:
            pass


# ─────────────────────────────────────────────
# Mode-select operator (set mode then start brush from pie menu)
# ─────────────────────────────────────────────
class OBJECT_OT_grab_brush_exit(bpy.types.Operator):
    bl_idname = "object.grab_brush_exit"
    bl_label = "Exit Move2Grab"
    bl_description = "End the current brush session, like Esc"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        if _active_grab_brush is not None:
            _active_grab_brush._finish(context)
        return {'FINISHED'}


class OBJECT_OT_grab_brush_set_mode(bpy.types.Operator):
    bl_idname = "object.grab_brush_set_mode"
    bl_label = "Grab Brush (Select Mode)"
    bl_options = {'REGISTER', 'UNDO'}

    mode: bpy.props.EnumProperty(
        items=[
            ('GRAB',    'Grab',    '3D move'),
            ('GRAB_2D', 'Grab 2D', 'Screen-space move'),
            ('PROJECT', 'Project', 'Face Project: paint vertices onto another mesh surface'),
            ('RELAX',   'Relax',   'Relax Slide: equalize edge lengths'),
        ],
        default='GRAB'
    )

    @classmethod
    def poll(cls, context):
        return OBJECT_OT_grab_brush.poll(context)

    def execute(self, context):
        context.scene.grab_brush_props.mode = self.mode
        if not _grab_brush_running:
            bpy.ops.object.grab_brush('INVOKE_DEFAULT', use_current_mode=True)
        return {'FINISHED'}


class OBJECT_OT_grab_brush_strength_popup(bpy.types.Operator):
    bl_idname = "object.grab_brush_strength_popup"
    bl_label = "Strength"
    bl_description = "Set Move2Grab strength from 0 to 1"

    strength: bpy.props.FloatProperty(
        name="Strength",
        default=0.5,
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        precision=3,
    )

    def invoke(self, context, event):
        self._original_strength = _clamp_strength(context.scene.grab_brush_props)
        self.strength = self._original_strength
        return context.window_manager.invoke_props_dialog(self, width=220)

    def draw(self, context):
        self.layout.prop(self, "strength", slider=True)

    def check(self, context):
        # Push the live slider value into props on every change so the
        # brush circle updates in real-time while scrolling / dragging.
        context.scene.grab_brush_props.strength = _normalize_strength_value(self.strength)
        for area in context.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
        return True

    def cancel(self, context):
        # Revert to the value that was active when the dialog opened.
        context.scene.grab_brush_props.strength = self._original_strength

    def execute(self, context):
        props = context.scene.grab_brush_props
        props.strength = _normalize_strength_value(self.strength)
        _clamp_strength(props)
        return {'FINISHED'}


# ─────────────────────────────────────────────
# Sub-pie: Brushes
# ─────────────────────────────────────────────
class OBJECT_OT_grab_brush_radius_popup(bpy.types.Operator):
    bl_idname = "object.grab_brush_radius_popup"
    bl_label = "Radius"
    bl_description = "Set Move2Grab radius from 5 to 500 pixels"

    radius: bpy.props.IntProperty(
        name="Radius (px)",
        default=80,
        min=RADIUS_MIN,
        max=RADIUS_MAX,
        soft_min=RADIUS_MIN,
        soft_max=RADIUS_MAX,
    )

    def invoke(self, context, event):
        self._original_radius = _clamp_radius(context.scene.grab_brush_props)
        self.radius = self._original_radius
        return context.window_manager.invoke_props_dialog(self, width=220)

    def draw(self, context):
        self.layout.prop(self, "radius", slider=True)

    def check(self, context):
        # Push the live slider value into props on every change so the
        # brush circle updates in real-time while scrolling / dragging.
        context.scene.grab_brush_props.radius = _normalize_radius_value(self.radius)
        for area in context.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
        return True

    def cancel(self, context):
        # Revert to the value that was active when the dialog opened.
        context.scene.grab_brush_props.radius = self._original_radius

    def execute(self, context):
        props = context.scene.grab_brush_props
        props.radius = _normalize_radius_value(self.radius)
        _clamp_radius(props)
        return {'FINISHED'}



# One explicit, session-local copy protects a mask while another add-on
# rebuilds an object's mesh. Never write to another add-on's data or prefs.
_saved_mask = None


def _mask_topology(mesh):
    from hashlib import blake2b
    from struct import Struct
    bm = bmesh.from_edit_mesh(mesh)
    bm.verts.index_update()
    digest = blake2b(digest_size=20)
    digest.update(Struct('<III').pack(len(bm.verts), len(bm.edges), len(bm.faces)))
    pair = Struct('<II')
    for e in bm.edges:
        a, b = e.verts
        digest.update(pair.pack(min(a.index, b.index), max(a.index, b.index)))
    for f in bm.faces:
        digest.update(array('I', [len(f.verts), *(v.index for v in f.verts)]).tobytes())
    return digest.digest()


class OBJECT_OT_grab_brush_mask_memory(bpy.types.Operator):
    bl_idname = 'object.grab_brush_mask_memory'
    bl_label = 'Move2Grab Mask Memory'
    bl_description = 'Keep one temporary mask during mesh rebuilds. Restore only on the same object and topology'
    bl_options = {'UNDO', 'INTERNAL'}
    restore: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return (not _grab_brush_running and context.mode == 'EDIT_MESH'
                and context.area is not None and context.area.type == 'VIEW_3D'
                and len(context.objects_in_mode_unique_data) == 1)

    def execute(self, context):
        global _saved_mask
        obj = context.active_object
        mesh = obj.data
        identity = (obj.session_uid, _mask_topology(mesh))
        if self.restore and (_saved_mask is None or _saved_mask[0] != identity):
            self.report({'WARNING'}, "No matching mask for this object and topology")
            return {'CANCELLED'}
        current = OBJECT_OT_grab_brush._selection_snapshot(self, context, [mesh])
        if not self.restore:
            current['states'] = [(None, *current['states'][0][1:])]
            _saved_mask = (identity, current)
            self.report({'INFO'}, "Mask held in memory until another save, reload or exit")
            return {'FINISHED'}
        saved = _saved_mask[1]
        remapped = dict(saved, states=[(mesh, *saved['states'][0][1:])])
        try:
            OBJECT_OT_grab_brush._restore_snapshot(self, remapped, context)
        except Exception as error:
            OBJECT_OT_grab_brush._restore_snapshot(self, current, context)
            self.report({'WARNING'}, "Restore cancelled: " + str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class OBJECT_OT_grab_brush_mask_step(bpy.types.Operator):
    bl_idname = 'object.grab_brush_mask_step'
    bl_label = 'Move2Grab Selection Step'
    bl_description = 'Grow or shrink selection weights by one visible edge ring'
    bl_options = {'INTERNAL'}

    action: bpy.props.EnumProperty(items=[
        ('GROW', 'Grow', 'Expand by one edge ring'),
        ('SHRINK', 'Shrink', 'Contract by one edge ring'),
    ])

    @classmethod
    def poll(cls, context):
        brush = _active_grab_brush
        return (brush is not None and not brush.is_grabbing and not brush._selection_pause
                and brush._mask_gesture is None and context.mode == 'EDIT_MESH'
                and context.area == brush._brush_area)

    def execute(self, context):
        _active_grab_brush._step_mask(context, self.action)
        return {'FINISHED'}


class VIEW3D_MT_PIE_grab_brush_modes(bpy.types.Menu):
    bl_label = "Brushes"

    def draw(self, context):
        pie = self.layout.menu_pie()

        # W: Grab
        op = pie.operator(
            "object.grab_brush_set_mode",
            text="Grab  [1]",
            icon='ORIENTATION_GLOBAL',
        )
        op.mode = 'GRAB'

        # E: Grab 2D
        op = pie.operator(
            "object.grab_brush_set_mode",
            text="Grab 2D  [2]",
            icon='FULLSCREEN_ENTER',
        )
        op.mode = 'GRAB_2D'

        # S: Project
        op = pie.operator(
            "object.grab_brush_set_mode",
            text="Project  [3]",
            icon='SNAP_FACE_CENTER',
        )
        op.mode = 'PROJECT'

        # N: Exit the brush session
        pie.operator("object.grab_brush_exit", text="Exit Move2Grab", icon='CANCEL')

        # NW: Relax Slide
        op = pie.operator(
            "object.grab_brush_set_mode",
            text="Relax Slide  [4]",
            icon='SMOOTHCURVE',
        )
        op.mode = 'RELAX'

        # These commands use the active session's own undo history.
        if _grab_brush_running:
            pie.operator("object.grab_brush_mask_step", text="Grow  [Ctrl +]", icon='ADD').action = 'GROW'
            pie.operator("object.grab_brush_mask_step", text="Shrink  [Ctrl -]", icon='REMOVE').action = 'SHRINK'
        else:
            pie.separator()
            pie.separator()

        # SE: Back to full Move2Grab menu
        pie.operator(
            "wm.call_menu_pie",
            text="Move2Grab",
        ).name = "VIEW3D_MT_PIE_grab_brush"


class OBJECT_OT_grab_brush_tolerance_popup(bpy.types.Operator):
    bl_idname = "object.grab_brush_tolerance_popup"
    bl_label = "Threshold"
    bl_description = "Set Move2Grab symmetry mirror tolerance"

    tolerance: bpy.props.FloatProperty(
        name="Threshold",
        default=0.001,
        min=0.0001,
        max=1.0,
        soft_min=0.0001,
        soft_max=1.0,
        precision=4,
        step=1,
    )

    def invoke(self, context, event):
        self._original_tolerance = context.scene.grab_brush_props.symmetry_tolerance
        self.tolerance = self._original_tolerance
        return context.window_manager.invoke_props_dialog(self, width=220)

    def draw(self, context):
        self.layout.prop(self, "tolerance", slider=True)

    def check(self, context):
        context.scene.grab_brush_props.symmetry_tolerance = self.tolerance
        return True

    def cancel(self, context):
        context.scene.grab_brush_props.symmetry_tolerance = self._original_tolerance

    def execute(self, context):
        context.scene.grab_brush_props.symmetry_tolerance = self.tolerance
        return {'FINISHED'}


# ─────────────────────────────────────────────
# Sub-pie: Symmetry
# ─────────────────────────────────────────────
class VIEW3D_MT_PIE_grab_brush_symmetry(bpy.types.Menu):
    bl_label = "Symmetry"

    def draw(self, context):
        props = context.scene.grab_brush_props
        pie = self.layout.menu_pie()

        # W: X axis
        pie.prop(props, "symmetry_x", toggle=True, text="X")

        # E: Y axis
        pie.prop(props, "symmetry_y", toggle=True, text="Y")

        # S: Switch between matching vertices and mirrored brush influence.
        pie.prop(props, "sculpt_symmetry", toggle=True)


        # N: Z axis
        pie.prop(props, "symmetry_z", toggle=True, text="Z")
        # NW: Matching tolerance is relevant only for the original mode.
        if not props.sculpt_symmetry:
            pie.operator("object.grab_brush_tolerance_popup", text=_tolerance_text(props))
        else:
            pie.separator()


# ─────────────────────────────────────────────
# Main pie menu
# ─────────────────────────────────────────────
class VIEW3D_MT_PIE_grab_brush(bpy.types.Menu):
    bl_label = "Move2Grab"

    def draw(self, context):
        props = context.scene.grab_brush_props
        pie = self.layout.menu_pie()

        # W: Brushes sub-pie
        pie.operator(
            "wm.call_menu_pie",
            text="Brushes",
            icon='BRUSH_DATA',
        ).name = "VIEW3D_MT_PIE_grab_brush_modes"

        # E: Symmetry sub-pie
        pie.operator(
            "wm.call_menu_pie",
            text="Symmetry",
            icon='MOD_MIRROR',
        ).name = "VIEW3D_MT_PIE_grab_brush_symmetry"

        # S: Strength popup
        pie.operator(
            "object.grab_brush_strength_popup",
            text=_strength_text(props),
        )

        # N: Radius popup
        pie.operator(
            "object.grab_brush_radius_popup",
            text=_radius_text(props),
        )

        # NW: Falloff
        pie.prop(props, "falloff", text="Falloff")

        # NE: Selected Only (Edit Mode only)
        row = pie.row()
        row.enabled = (context.mode == 'EDIT_MESH')
        row.prop(props, "selected_only", icon='RESTRICT_SELECT_OFF')

        # SW: Pause the brush for selection-only interaction.
        pie.operator(
            "object.grab_brush_select_pause",
            text="Select Elements",
            icon='RESTRICT_SELECT_OFF',
        )

        # SE: Face Project snap toggle
        ts = context.scene.tool_settings
        fp_active = ts.use_snap and 'FACE_PROJECT' in ts.snap_elements_individual
        icon = 'SNAP_ON' if fp_active else 'SNAP_OFF'
        pie.operator(
            "object.grab_brush_snap_face_project",
            text="Face Project  ON" if fp_active else "Face Project  OFF",
            icon=icon,
        )


# ─────────────────────────────────────────────
# Pie menu call operator
# ─────────────────────────────────────────────
class OBJECT_OT_grab_brush_pie(bpy.types.Operator):
    bl_idname = "object.grab_brush_pie"
    bl_label = "Move2Grab Pie Menu"
    bl_description = "Open Move2Grab full settings pie menu"

    def invoke(self, context, event):
        bpy.ops.wm.call_menu_pie('INVOKE_DEFAULT', name="VIEW3D_MT_PIE_grab_brush")
        return {'FINISHED'}


class OBJECT_OT_grab_brush_modes_pie(bpy.types.Operator):
    bl_idname = "object.grab_brush_modes_pie"
    bl_label = "Move2Grab — Select Brush"
    bl_description = "Open brush selection pie menu (Grab / Grab 2D / Project / Relax / Mask)"

    def invoke(self, context, event):
        bpy.ops.wm.call_menu_pie('INVOKE_DEFAULT', name="VIEW3D_MT_PIE_grab_brush_modes")
        return {'FINISHED'}


# Only selection operators may run while the brush is paused for selection.
_SELECTION_OPERATORS = frozenset({
    'view3d.select', 'view3d.select_box', 'view3d.select_circle', 'view3d.select_lasso',
    'mesh.select_mode', 'mesh.select_all', 'mesh.loop_select', 'mesh.edgering_select',
    'mesh.shortest_path_pick', 'mesh.select_linked_pick', 'mesh.select_linked',
    'mesh.select_more', 'mesh.select_less', 'mesh.select_next_item', 'mesh.select_prev_item',
    'mesh.select_axis', 'mesh.select_nth', 'mesh.select_random', 'mesh.select_similar',
    'mesh.select_mirror', 'mesh.select_loose', 'mesh.select_non_manifold',
    'mesh.select_face_by_sides', 'mesh.select_ungrouped', 'mesh.select_interior_faces',
    'mesh.select_side_of_active', 'mesh.region_to_loop', 'mesh.loop_to_region',
    'mesh.edges_select_sharp', 'mesh.faces_select_linked_flat',
})


def _selection_keymap_dispatch(context, event, value=None, held_keys=()):
    kc = context.window_manager.keyconfigs.user
    if kc is None:
        return False
    # Mesh-specific modifiers take precedence over ordinary viewport clicks.
    maps = [kc.keymaps.get('Mesh'), kc.keymaps.get('3D View')]
    maps += [km for km in kc.keymaps if km.name.startswith('3D View Tool: Edit Mesh, Select')]
    event_value = value if value is not None else event.value
    for km in maps:
        if km is None:
            continue
        for item in km.keymap_items:
            if (not item.active or item.idname not in _SELECTION_OPERATORS
                    or item.type != event.type or item.value not in {'ANY', event_value}):
                continue
            if not item.any and not all(
                    getattr(item, mod) in (-1, bool(getattr(event, mod)))
                    for mod in ('shift', 'ctrl', 'alt', 'oskey')):
                continue
            if item.key_modifier != 'NONE' and item.key_modifier not in held_keys:
                continue
            module, name = item.idname.split('.', 1)
            operator = getattr(getattr(bpy.ops, module), name)
            if not operator.poll():
                continue
            props = item.properties
            kwargs = {prop.identifier: getattr(props, prop.identifier)
                      for prop in props.bl_rna.properties
                      if prop.identifier != 'rna_type' and props.is_property_set(prop.identifier)}
            if item.idname == 'view3d.select':
                kwargs['location'] = (event.mouse_region_x, event.mouse_region_y)
                available = {prop.identifier for prop in props.bl_rna.properties}
                for option in ('wait_to_deselect_others', 'pass_through'):
                    if option in available:
                        kwargs[option] = False
            operator('INVOKE_DEFAULT', **kwargs)
            return True
    return False


class VIEW3D_MT_PIE_grab_brush_selection(bpy.types.Menu):
    bl_label = "Selection"

    def draw(self, context):
        pie = self.layout.menu_pie()
        for mode, label, icon in (
                ('VERT', 'Vertex', 'VERTEXSEL'),
                ('FACE', 'Face', 'FACESEL'),
                ('EDGE', 'Edge', 'EDGESEL')):
            op = pie.operator('mesh.select_mode', text=label, icon=icon)
            op.type = mode
        pie.operator('object.grab_brush_select_resume',
                     text='Resume Selected Only', icon='BRUSH_DATA')


def _shortcut_matches(context, event, operator_id):
    kc = context.window_manager.keyconfigs.user
    km = kc.keymaps.get('Mesh') if kc else None
    if km is None:
        return False
    for kmi in km.keymap_items:
        if (not kmi.active or kmi.idname != operator_id
                or kmi.type != event.type or kmi.value not in {'ANY', event.value}):
            continue
        if kmi.any or all(getattr(kmi, modifier) in (-1, bool(getattr(event, modifier)))
                          for modifier in ('ctrl', 'shift', 'alt', 'oskey')):
            return True
    return False


class OBJECT_OT_grab_brush_select_pause(bpy.types.Operator):
    bl_idname = "object.grab_brush_select_pause"
    bl_label = "Move2Grab — Selection Only Pause"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return (_active_grab_brush is not None and context.mode == 'EDIT_MESH'
                and not _active_grab_brush._selection_pause
                and not _active_grab_brush.is_grabbing)

    def execute(self, context):
        _active_grab_brush._begin_selection_pause(context)
        return {'FINISHED'}


class OBJECT_OT_grab_brush_select_resume(bpy.types.Operator):
    bl_idname = "object.grab_brush_select_resume"
    bl_label = "Move2Grab — Resume Selected Only"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return (_active_grab_brush is not None and context.mode == 'EDIT_MESH'
                and _active_grab_brush._selection_pause)

    def execute(self, context):
        _active_grab_brush._end_selection_pause(context)
        return {'FINISHED'}


class Move2GrabPreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    def draw(self, context):
        layout = self.layout
        layout.label(text="Edit Mode Shortcuts", icon='KEYINGSET')
        kc = context.window_manager.keyconfigs.user
        km = kc.keymaps.get('Mesh') if kc else None
        shortcuts = (
            ('object.grab_brush_unselected_g', 'Start / Brushes pie (nothing selected)'),
            ('object.grab_brush_selected_start', 'Start with Selected Only'),
            ('object.grab_brush_select_pause', 'Pause brush / Select mesh elements'),
            ('object.grab_brush_select_resume', 'Resume brush with Selected Only'),
        )
        for idname, label in shortcuts:
            items = [item for item in km.keymap_items if item.idname == idname] if km else []
            if not items:
                layout.label(text=label + ': keymap unavailable')
                continue
            for item in items:
                row = layout.row(align=True)
                row.prop(item, 'active', text='')
                row.label(text=label)
                row.prop(item, 'type', text='', full_event=True)
        layout.label(text="Click a shortcut field, then press the new key combination.")
        layout.label(text="Save Preferences to keep changes if Auto-Save is disabled.")


class OBJECT_OT_grab_brush_selected_start(bpy.types.Operator):
    bl_idname = "object.grab_brush_selected_start"
    bl_label = "Move2Grab — Selected Only"
    bl_description = "Enable Selected Only and start Grab 2D in Edit Mode"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return (OBJECT_OT_grab_brush.poll(context)
                and context.area is not None and context.area.type == 'VIEW_3D'
                and context.region is not None and context.region.type == 'WINDOW')

    def invoke(self, context, event):
        context.scene.grab_brush_props.selected_only = True
        if _grab_brush_running:
            return {'FINISHED'}
        return bpy.ops.object.grab_brush('INVOKE_DEFAULT')


class OBJECT_OT_grab_brush_unselected_g(bpy.types.Operator):
    bl_idname = "object.grab_brush_unselected_g"
    bl_label = "Move2Grab — G with No Selection"
    bl_description = "Tap G to start Grab 2D; drag with G to open the original pie"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        if (
            _grab_brush_running
            or context.mode != 'EDIT_MESH'
            or context.area is None or context.area.type != 'VIEW_3D'
            or context.region is None or context.region.type != 'WINDOW'
            or context.active_object is None
            or context.active_object.type != 'MESH'
        ):
            return False

        # Read live Edit Mode data, including other meshes in multi-object edit.
        for obj in context.objects_in_mode_unique_data:
            if obj.type != 'MESH':
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            if any(elem.select for elems in (bm.verts, bm.edges, bm.faces)
                   for elem in elems):
                return False
        return True

    def invoke(self, context, event):
        if not self.poll(context):
            return {'PASS_THROUGH'}
        self._trigger_key = event.type
        self._start_mouse = (event.mouse_x, event.mouse_y)
        self._area = context.area
        # Use Blender's own drag sensitivity, without a custom menu or timer.
        self._drag_threshold = max(1, context.preferences.inputs.drag_threshold)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if context.area != self._area or not self.poll(context):
            return {'CANCELLED'}
        if event.type in {'ESC', 'RIGHTMOUSE', 'WINDOW_DEACTIVATE'}:
            return {'CANCELLED'}
        if event.type == 'MOUSEMOVE':
            dx = event.mouse_x - self._start_mouse[0]
            dy = event.mouse_y - self._start_mouse[1]
            if max(abs(dx), abs(dy)) >= self._drag_threshold:
                # Hand all menu drawing, actions, and confirmation to the
                # original Blender pie menu. No custom sectors or overlay.
                bpy.ops.wm.call_menu_pie(
                    'INVOKE_DEFAULT', name='VIEW3D_MT_PIE_grab_brush_modes')
                return {'FINISHED'}
        if event.type == self._trigger_key and event.value == 'RELEASE':
            bpy.ops.object.grab_brush('INVOKE_DEFAULT')
            return {'FINISHED'}
        return {'RUNNING_MODAL'}


# ─────────────────────────────────────────────
# Brush-select pie  (shown when brush is NOT active, G with nothing selected)
# Shows only the 5 brushes so you can immediately start one.
# ─────────────────────────────────────────────
class VIEW3D_MT_PIE_grab_brush_start(bpy.types.Menu):
    bl_label = "Move2Grab — Select Brush"

    def draw(self, context):
        pie = self.layout.menu_pie()

        # W: Grab [1]
        op = pie.operator(
            "object.grab_brush_set_mode",
            text="Grab  [1]",
            icon='ORIENTATION_GLOBAL',
        )
        op.mode = 'GRAB'

        # E: Grab 2D [2]
        op = pie.operator(
            "object.grab_brush_set_mode",
            text="Grab 2D  [2]",
            icon='FULLSCREEN_ENTER',
        )
        op.mode = 'GRAB_2D'

        # S: Project [3]
        op = pie.operator(
            "object.grab_brush_set_mode",
            text="Project  [3]",
            icon='SNAP_FACE_CENTER',
        )
        op.mode = 'PROJECT'

        # N: Relax Slide [4]
        op = pie.operator(
            "object.grab_brush_set_mode",
            text="Relax Slide  [4]",
            icon='SMOOTHCURVE',
        )
        op.mode = 'RELAX'


# ─────────────────────────────────────────────
# Property group
# ─────────────────────────────────────────────
class GrabBrushProps(bpy.types.PropertyGroup):
    mode: bpy.props.EnumProperty(
        name="Brush Mode",
        items=[
            ('GRAB',    'Grab',    '3D move: apply the same 3D vector to all vertices'),
            ('GRAB_2D', 'Grab 2D', 'Screen move: move vertices in screen space (preserves depth)'),
            ('PROJECT', 'Project', 'Face Project: paint vertices onto another mesh surface'),
            ('RELAX',   'Relax',   'Relax Slide: equalize edge lengths within brush radius'),
        ],
        default='GRAB_2D', update=_switch_brush_profile,
    )
    radius: bpy.props.IntProperty(
        name="Radius (px)",
        default=80,
        min=RADIUS_MIN,
        max=RADIUS_MAX,
        soft_min=RADIUS_MIN,
        soft_max=RADIUS_MAX,
        update=_update_radius,
    )
    strength: bpy.props.FloatProperty(
        name="Strength",
        default=0.5,
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        precision=3,
        update=_update_strength,
    )
    falloff: bpy.props.EnumProperty(
        name="Falloff",
        items=[
            ('SMOOTH',   'Smooth',   'Smoothstep curve'),
            ('SPHERE',   'Sphere',   'Spherical falloff'),
            ('ROOT',     'Root',     'Square root falloff'),
            ('LINEAR',   'Linear',   'Linear falloff'),
            ('CONSTANT', 'Constant', 'Uniform influence'),
        ],
        default='SMOOTH', update=_store_brush_profile,
    )
    selected_only: bpy.props.BoolProperty(
        name="Selected Only",
        description="Apply brush only to selected Vertex / Edge / Face (Edit Mode only). Selection remains visible when disabled.",
        default=False,
        update=_update_selected_only,
    )
    selection_blur_mode: bpy.props.EnumProperty(
        name="Selection Blur",
        items=[
            ('GROW', 'Grow + Blur', 'Keep the core, feather the border and expand on repeated clicks'),
            ('AVERAGE', 'Classic', 'Average with visible neighbors as in Move2Grab 3.4'),
            ('SURFACE', 'Surface Distance', 'Measure the feather along visible edges in world units'),
        ],
        default='GROW',
    )
    show_cursor_status: bpy.props.BoolProperty(
        name="Cursor Status", default=True,
        description="Show brush, size, strength, selection, blur, topology and symmetry at the pointer",
    )
    undo_budget_mb: bpy.props.IntProperty(
        name="Undo Budget (MiB)", default=256, min=1, max=4096,
        description="Combined per-session undo and redo estimate. Oldest steps are discarded first",
    )
    selection_distance: bpy.props.FloatProperty(
        name="Feather Width", subtype='DISTANCE', unit='LENGTH', precision=4,
        description="World-space width to zero weight. Use a width larger than local edge spacing",
        default=0.1, min=0.000001, soft_max=1.0,
    )
    selection_feather: bpy.props.IntProperty(
        name="Feather Rings",
        description="Number of soft edge rings outside the selection core",
        default=2, min=1, max=6,
    )
    use_automasking_topology: bpy.props.BoolProperty(
        name="Topology Automasking",
        description="Limit the brush to connected geometry",
        default=False,
    )
    sculpt_symmetry: bpy.props.BoolProperty(
        name="Sculpt Symmetry",
        description="Mirror brush influence across local XYZ planes without matching vertex pairs; off uses vertex matching",
        default=False,
    )
    symmetry_x: bpy.props.BoolProperty(
        name="X",
        description="X-axis symmetry (local space)",
        default=False
    )
    symmetry_y: bpy.props.BoolProperty(
        name="Y",
        description="Y-axis symmetry (local space)",
        default=False
    )
    symmetry_z: bpy.props.BoolProperty(
        name="Z",
        description="Z-axis symmetry (local space)",
        default=False
    )
    symmetry_tolerance: bpy.props.FloatProperty(
        name="Mirror Tolerance",
        description="Distance tolerance when searching for mirror vertices (local units)",
        default=0.001,
        min=0.0001,
        max=1.0,
        precision=4,
        step=1
    )


# ─────────────────────────────────────────────
# Sidebar panel
# ─────────────────────────────────────────────
class VIEW3D_PT_grab_brush(bpy.types.Panel):
    bl_label = "Move2Grab"
    bl_idname = "VIEW3D_PT_object_grab_brush"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Move2Grab'

    def draw(self, context):
        layout = self.layout
        props = context.scene.grab_brush_props
        in_edit = (context.mode == 'EDIT_MESH')

        # mode selector buttons
        row = layout.row(align=True)
        row.prop(props, "mode", expand=True)

        layout.separator()

        # Drawing must not write Scene properties. Normalize in operators
        # and property update callbacks, where data writes are allowed.
        col = layout.column(align=True)
        col.prop(props, "radius", slider=True)
        col.prop(props, "strength", slider=True)
        col.prop(props, "falloff")
        col.prop(props, "show_cursor_status", toggle=True)
        col.prop(props, "undo_budget_mb")

        # Symmetry
        layout.separator()
        sym_box = layout.box()
        sym_box.label(text="Symmetry", icon='MOD_MIRROR')
        sym_box.prop(props, "sculpt_symmetry", toggle=True)
        row = sym_box.row(align=True)
        row.prop(props, "symmetry_x", toggle=True)
        row.prop(props, "symmetry_y", toggle=True)
        row.prop(props, "symmetry_z", toggle=True)
        if not props.sculpt_symmetry and (props.symmetry_x or props.symmetry_y or props.symmetry_z):
            sym_box.prop(props, "symmetry_tolerance")

        layout.separator()

        row = layout.row()
        row.prop(props, "selected_only", icon='RESTRICT_SELECT_OFF')
        row.enabled = in_edit
        box = layout.box()
        box.prop(props, "selection_blur_mode")
        if props.selection_blur_mode == 'GROW':
            box.prop(props, "selection_feather", slider=True)
        elif props.selection_blur_mode == 'SURFACE':
            box.prop(props, "selection_distance")
        box.label(text="Ctrl +/-: Grow / Shrink")
        box.label(text="Ctrl + Click: Blur", icon='MOUSE_LMB')
        box.label(text="Ctrl + Alt + Click: Sharpen")
        box.label(text="Temporary Mask · Edit Mode")
        row = box.row(align=True)
        row.operator("object.grab_brush_mask_memory", text="Store Mask").restore = False
        restore = row.row(align=True)
        restore.enabled = _saved_mask is not None
        restore.operator("object.grab_brush_mask_memory", text="Restore Mask").restore = True
        row = layout.row()
        row.prop(_topology_settings(context), 'use_automasking_topology',
                 text='Topology Automasking (T)')
        row.enabled = in_edit
        if not in_edit:
            layout.label(text="Works in Edit Mode only", icon='INFO')

        layout.separator()
        layout.operator("object.grab_brush", text="Start Move2Grab", icon='BRUSH_DATA')

        layout.separator()
        box = layout.box()
        box.label(text="Controls", icon='INFO')
        col = box.column(align=True)
        col.label(text="Ctrl+Shift+G: Start with Selected Only")
        col.label(text="G: Tap = Grab 2D")
        col.label(text="Hold G + drag: Open original Brushes pie")
        col.label(text="LMB Drag       : Move / Project / Relax")
        col.label(text="Shift+Drag     : Smooth brush")
        col.label(text="Z              : Show Overlays on/off")
        col.label(text="T              : Topology Automasking on/off")
        col.label(text="Ctrl+Shift+Drag : Show only lasso region")
        col.label(text="+ Alt          : Hide lasso region")
        col.label(text="Ctrl+Shift+Click background : Show all")
        col.label(text="Ctrl+Shift+Drag empty : Invert visibility")
        col.label(text="Ctrl+Shift+Click mesh : Face Set / island")
        col.label(text="Space while visibility lasso : Move outline")
        col.label(text="F              : Adjust radius")
        col.label(text="[ / ]          : Radius - / + 5 px")
        col.label(text="1              : Switch to Grab")
        col.label(text="2              : Switch to Grab 2D")
        col.label(text="3              : Switch to Project")
        col.label(text="4              : Switch to Relax Slide")

        col.label(text="G              : Open settings pie")
        col.label(text="Tab            : Open Brushes pie")
        col.label(text="Ctrl+Drag      : Lasso Select (Add)")
        col.label(text="Ctrl+Alt / Alt+Drag : Lasso Subtract")
        col.label(text="Ctrl+Click background : Invert selection")
        col.label(text="Ctrl+Drag empty space : Clear selection")
        col.label(text="Ctrl+Click mesh : Blend selection edge")
        col.label(text="Ctrl+Alt+Click mesh : Sharpen selection")
        col.label(text="Orange shading : Selection weight")
        col.label(text="C              : Box Select (brush resumes)")
        col.label(text="S              : Toggle Selected Only")
        col.label(text="Shift+S        : Pause for selection only")
        col.label(text="G (selection pause): Resume Selected Only")
        col.label(text="Tab (selection pause): Selection pie")
        col.label(text="Shortcuts: Preferences > Add-ons > Move2Grab")
        col.label(text="Ctrl+Z         : Undo stroke / selection")
        col.label(text="Ctrl+Shift+Z   : Redo stroke / selection")
        col.label(text="Enter / ESC / RMB : Exit")

        layout.separator()
        box2 = layout.box()
        box2.label(text="Supported Modes", icon='MESH_DATA')
        col2 = box2.column(align=True)
        col2.label(text="• Edit > Vertex / Edge / Face Mode")


# ─────────────────────────────────────────────
# Face Project snap toggle operator
# ─────────────────────────────────────────────
class OBJECT_OT_grab_brush_snap_face_project(bpy.types.Operator):
    bl_idname = "object.grab_brush_snap_face_project"
    bl_label = "Toggle Face Project Snap"
    bl_description = "Toggle Face Project in Snap Target for Individual Elements"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ts = context.scene.tool_settings
        if ts.use_snap and 'FACE_PROJECT' in ts.snap_elements_individual:
            ts.use_snap = False
            ts.snap_elements_individual -= {'FACE_PROJECT'}
        else:
            ts.snap_elements_individual |= {'FACE_PROJECT'}
            ts.use_snap = True
        return {'FINISHED'}


# ─────────────────────────────────────────────
# Registration
# ─────────────────────────────────────────────
classes = [
    Move2GrabPreferences,
    OBJECT_OT_grab_brush_select_pause,
    OBJECT_OT_grab_brush_select_resume,
    GrabBrushProps,
    OBJECT_OT_grab_brush,
    OBJECT_OT_grab_brush_set_mode,
    OBJECT_OT_grab_brush_exit,
    OBJECT_OT_grab_brush_strength_popup,
    OBJECT_OT_grab_brush_radius_popup,
    OBJECT_OT_grab_brush_tolerance_popup,
    OBJECT_OT_grab_brush_mask_memory,
    OBJECT_OT_grab_brush_mask_step,
    VIEW3D_MT_PIE_grab_brush_modes,
    VIEW3D_MT_PIE_grab_brush_selection,
    VIEW3D_MT_PIE_grab_brush_symmetry,
    VIEW3D_MT_PIE_grab_brush,
    VIEW3D_MT_PIE_grab_brush_start,
    OBJECT_OT_grab_brush_pie,
    OBJECT_OT_grab_brush_modes_pie,
    OBJECT_OT_grab_brush_unselected_g,
    OBJECT_OT_grab_brush_selected_start,
    OBJECT_OT_grab_brush_snap_face_project,
    VIEW3D_PT_grab_brush,
]


addon_keymaps = []


def register():
    global _selection_highlight_saved_colors
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.grab_brush_props = bpy.props.PointerProperty(type=GrabBrushProps)
    try:
        _selection_highlight_saved_colors = _selection_highlight_colors()
        props = bpy.context.scene.grab_brush_props
        _clamp_radius(props)
        _clamp_strength(props)
    except Exception:
        pass

    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if kc:
        km_edit = kc.keymaps.new(name='Mesh', space_type='EMPTY', region_type='WINDOW')

        # Remove only this add-on's stale shortcuts; preserve other pie menus.
        own_operators = {
            'object.grab_brush',
            'object.grab_brush_pie',
            'object.grab_brush_modes_pie',
            'object.grab_brush_unselected_g',
            'object.grab_brush_selected_start',
            'object.grab_brush_select_pause',
            'object.grab_brush_select_resume',
        }
        own_menus = {
            'VIEW3D_MT_PIE_grab_brush',
            'VIEW3D_MT_PIE_grab_brush_modes',
            'VIEW3D_MT_PIE_grab_brush_start',
            'VIEW3D_MT_PIE_grab_brush_symmetry',
        }
        for kmi in list(km_edit.keymap_items):
            own_entry = kmi.idname in own_operators or (
                kmi.idname == 'wm.call_menu_pie'
                and getattr(kmi.properties, 'name', '') in own_menus
            )
            if kmi.type == 'G' and own_entry:
                km_edit.keymap_items.remove(kmi)

        # A failed poll leaves G available for Blender's normal move binding.
        kmi_edit = km_edit.keymap_items.new(
            'object.grab_brush_unselected_g',
            type='G', value='PRESS',
            ctrl=False, shift=False, alt=False, oskey=False, head=True,
        )
        addon_keymaps.append((km_edit, kmi_edit))
        kmi_selected = km_edit.keymap_items.new(
            'object.grab_brush_selected_start',
            type='G', value='PRESS', ctrl=True, shift=True,
            alt=False, oskey=False, head=True,
        )
        addon_keymaps.append((km_edit, kmi_selected))
        for operator_id, key, shift in (
                ('object.grab_brush_select_pause', 'S', True),
                ('object.grab_brush_select_resume', 'G', False)):
            item = km_edit.keymap_items.new(
                operator_id, type=key, value='PRESS',
                ctrl=False, shift=shift, alt=False, oskey=False, head=True)
            addon_keymaps.append((km_edit, item))


def unregister():
    global _active_grab_brush, _grab_brush_running, _saved_mask
    _saved_mask = None
    if _active_grab_brush is not None:
        try:
            _active_grab_brush._finish(bpy.context)
        except (AttributeError, ReferenceError, RuntimeError):
            _clear_brush_draw_handlers(_active_grab_brush)
    _active_grab_brush = None
    _grab_brush_running = False
    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.grab_brush_props


if __name__ == "__main__":
    register()
