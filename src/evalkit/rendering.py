"""Replay rendering with MuJoCo scene geometry and a driver-independent CPU fallback.

OpenGL remains the preferred renderer. The fallback ray casts the actual transformed
primitives and depth-rasterizes compiled mesh triangles. It uses MuJoCo's scene/camera,
never changes poses, and uses NumPy (SciPy only for explicit convex-hull display).
Materials use solid flat RGB lighting; textures, transparency, reflections and cast
shadows are not reproduced by this backend.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np


def renderer(model, height, width):
    backend = os.environ.get("IB_REPLAY_RENDERER", "auto")
    if backend not in ("auto", "opengl", "software"):
        raise ValueError("IB_REPLAY_RENDERER must be auto, opengl or software")
    if backend == "software":
        return SoftwareRenderer(model, height, width)
    try:
        result = mujoco.Renderer(model, height, width)
        result.backend_info = {"backend": "opengl"}
        return result
    except Exception as error:
        if backend == "opengl":
            raise
        return SoftwareRenderer(model, height, width, f"{type(error).__name__}: {error}")


class SoftwareRenderer:
    """The scene/update/render/close interface used by both replay-frame writers."""

    def __init__(self, model, height, width, reason=""):
        self.model, self.height, self.width = model, height, width
        self.scene = mujoco.MjvScene(model, maxgeom=10000)
        self.option = mujoco.MjvOption()
        self.backend_info = {
            "backend": "software",
            "fallback_reason": reason,
            "materials": (
                "solid flat RGB lighting; no textures, transparency, reflections or cast shadows"
            ),
        }
        self._meshes = {}

    def update_scene(self, data, camera):
        mujoco.mjv_updateScene(
            self.model,
            data,
            self.option,
            None,
            camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scene,
        )

    def close(self):
        pass  # No graphics context or native renderer resource is allocated.

    def render(self):
        cam = self.scene.camera[0]
        self.origin = np.asarray(cam.pos).copy()
        self.forward, self.up = np.asarray(cam.forward), np.asarray(cam.up)
        self.right = np.cross(self.forward, self.up)
        self.focal = self.height / (2 * np.tan(np.radians(self.model.vis.global_.fovy) / 2))
        y, x = np.mgrid[: self.height, : self.width]
        self.rays = (
            self.forward
            + (x[..., None] + 0.5 - self.width / 2) / self.focal * self.right
            - (y[..., None] + 0.5 - self.height / 2) / self.focal * self.up
        )
        self.depth = np.full((self.height, self.width), np.inf)
        self.image = np.full((self.height, self.width, 3), [28, 32, 40], dtype=np.uint8)
        for geom in self.scene.geoms[: self.scene.ngeom]:
            if geom.rgba[3] <= 0 or abs(np.linalg.det(np.asarray(geom.mat).reshape(3, 3))) < 0.5:
                continue
            kind = int(geom.type)
            if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
                self._mesh(geom)
            elif kind == int(mujoco.mjtGeom.mjGEOM_HFIELD):
                self._heightfield(geom)
            elif 0 <= kind <= int(mujoco.mjtGeom.mjGEOM_BOX):
                self._primitive(geom)
            else:
                raise ValueError(f"Software rendering does not support MuJoCo geom type {kind}")
        return self.image

    def _shade(self, normals, rgba):
        length = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 1e-14)
        light = np.array([0.25, -0.35, 0.9])
        light /= np.linalg.norm(light)
        brightness = 0.35 + 0.65 * np.abs(normals @ light)
        return np.clip(brightness[..., None] * np.asarray(rgba)[:3] * 255, 0, 255).astype(np.uint8)

    def _project(self, vertices):
        delta = vertices - self.origin
        z = delta @ self.forward
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = np.column_stack(
                (
                    self.width / 2 + self.focal * (delta @ self.right) / z,
                    self.height / 2 - self.focal * (delta @ self.up) / z,
                )
            )
        return xy, z

    def _region(self, geom):
        kind, size = int(geom.type), np.asarray(geom.size)
        if kind == int(mujoco.mjtGeom.mjGEOM_PLANE):
            return 0, self.width, 0, self.height
        if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            bounds = np.array([size[0], size[0], size[0] + size[1]])
        elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            bounds = np.array([size[0], size[0], size[1]])
        elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            bounds = np.repeat(size[0], 3)
        else:
            bounds = size
        signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
        vertices = signs * bounds @ np.asarray(geom.mat).reshape(3, 3).T + geom.pos
        xy, z = self._project(vertices)
        if np.any(z <= 1e-6):
            return 0, self.width, 0, self.height
        lo, hi = np.floor(xy.min(0)).astype(int), np.ceil(xy.max(0)).astype(int) + 1
        return max(0, lo[0]), min(self.width, hi[0]), max(0, lo[1]), min(self.height, hi[1])

    def _primitive(self, geom):
        x0, x1, y0, y1 = self._region(geom)
        if x1 <= x0 or y1 <= y0:
            return
        rotation = np.asarray(geom.mat).reshape(3, 3)
        o = (self.origin - geom.pos) @ rotation
        d = self.rays[y0:y1, x0:x1] @ rotation
        kind, size = int(geom.type), np.asarray(geom.size)
        t = np.full(d.shape[:2], np.inf)
        normal = np.zeros_like(d)

        def offer(candidate, n, valid=True):
            mask = valid & np.isfinite(candidate) & (candidate > 1e-6) & (candidate < t)
            t[mask] = candidate[mask]
            normal[mask] = np.broadcast_to(n, d.shape)[mask]

        def sphere(center, radii, hemisphere=None):
            a, b = d / radii, (o - center) / radii
            aa = np.sum(a * a, axis=-1)
            bb = np.sum(a * b, axis=-1)
            disc = bb * bb - aa * (b @ b - 1)
            root = np.sqrt(np.maximum(0, disc))
            for sign in (-1, 1):
                hit = (-bb + sign * root) / aa
                point = o + hit[..., None] * d
                valid = disc >= 0
                if hemisphere is not None:
                    valid &= hemisphere(point[..., 2])
                offer(hit, (point - center) / (radii * radii), valid)

        with np.errstate(divide="ignore", invalid="ignore"):
            if kind in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
                sphere(
                    np.zeros(3),
                    size if kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID) else np.repeat(size[0], 3),
                )
            elif kind in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
                r, half = size[:2]
                aa, bb = np.sum(d[..., :2] ** 2, axis=-1), np.sum(d[..., :2] * o[:2], axis=-1)
                disc = bb * bb - aa * (o[:2] @ o[:2] - r * r)
                for sign in (-1, 1):
                    hit = (-bb + sign * np.sqrt(np.maximum(0, disc))) / aa
                    point = o + hit[..., None] * d
                    offer(
                        hit,
                        np.concatenate((point[..., :2], np.zeros_like(point[..., :1])), -1),
                        (disc >= 0) & (np.abs(point[..., 2]) <= half),
                    )
                for side in (-1, 1):
                    if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                        sphere(
                            np.array([0, 0, side * half]),
                            np.repeat(r, 3),
                            lambda z, s=side: s * z >= half,
                        )
                    else:
                        hit = (side * half - o[2]) / d[..., 2]
                        point = o + hit[..., None] * d
                        offer(hit, np.array([0, 0, side]), np.sum(point[..., :2] ** 2, -1) <= r * r)
            elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
                a, b = (-size - o) / d, (size - o) / d
                near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
                hit = np.where(near > 1e-6, near, far)
                point = o + hit[..., None] * d
                axis = np.argmax(np.abs(point / size), axis=-1)
                n = np.eye(3)[axis] * np.take_along_axis(np.sign(point), axis[..., None], -1)
                offer(hit, n, far >= near)
            elif kind == int(mujoco.mjtGeom.mjGEOM_PLANE):
                hit = -o[2] / d[..., 2]
                offer(hit, np.array([0, 0, 1]))
            else:
                raise ValueError(f"Unsupported primitive {kind}")
        depth = self.depth[y0:y1, x0:x1]
        mask = t < depth
        depth[mask] = t[mask]
        self.image[y0:y1, x0:x1][mask] = self._shade(normal[mask] @ rotation.T, geom.rgba)

    def _mesh(self, geom):
        # mjvGeom data IDs address pairs of display lists: original mesh, hull.
        # They are not mjModel mesh IDs (except for the first mesh).
        data_id = int(geom.dataid)
        mid = data_id // 2
        if data_id not in self._meshes:
            v, f = int(self.model.mesh_vertadr[mid]), int(self.model.mesh_faceadr[mid])
            vertices = self.model.mesh_vert[v : v + self.model.mesh_vertnum[mid]].copy()
            faces = self.model.mesh_face[f : f + self.model.mesh_facenum[mid]].copy()
            if data_id % 2:
                from scipy.spatial import ConvexHull

                faces = ConvexHull(vertices).simplices
            self._meshes[data_id] = (
                vertices,
                faces,
            )
        vertices, faces = self._meshes[data_id]
        world = vertices @ np.asarray(geom.mat).reshape(3, 3).T + geom.pos
        self._triangles(world, faces, geom.rgba)

    def _heightfield(self, geom):
        i = int(geom.dataid)
        rows, cols = int(self.model.hfield_nrow[i]), int(self.model.hfield_ncol[i])
        start = int(self.model.hfield_adr[i])
        size = self.model.hfield_size[i]
        x, y = np.meshgrid(
            np.linspace(-size[0], size[0], cols), np.linspace(-size[1], size[1], rows)
        )
        z = self.model.hfield_data[start : start + rows * cols].reshape(rows, cols) * size[2]
        vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        a = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
        faces = np.concatenate(
            (
                np.column_stack((a, a + 1, a + cols)),
                np.column_stack((a + 1, a + cols + 1, a + cols)),
            )
        )
        self._triangles(
            vertices @ np.asarray(geom.mat).reshape(3, 3).T + geom.pos, faces, geom.rgba
        )

    def _triangles(self, vertices, faces, rgba):
        xy, z = self._project(vertices)
        near = 1e-5
        in_front = z[faces] >= near - 1e-10
        for ids in faces[~in_front.all(axis=1) & in_front.any(axis=1)]:
            # Clip in world space before perspective division, including faces
            # crossing the camera plane. Entirely hidden triangles disappear.
            polygon = []
            previous, old_z = vertices[ids[-1]], z[ids[-1]]
            for index in ids:
                current, new_z = vertices[index], z[index]
                if (old_z >= near) != (new_z >= near):
                    polygon.append(
                        previous + (current - previous) * ((near - old_z) / (new_z - old_z))
                    )
                if new_z >= near:
                    polygon.append(current)
                previous, old_z = current, new_z
            if len(polygon) >= 3:
                self._triangles(
                    np.asarray(polygon),
                    np.array([[0, i, i + 1] for i in range(1, len(polygon) - 1)]),
                    rgba,
                )
        faces = faces[in_front.all(axis=1)]
        if len(faces) == 0:
            return
        triangles = xy[faces]
        # A triangle can cover a sample only if its bounding box contains a pixel
        # centre. Cull all other faces in arrays before entering the raster loop;
        # this preserves every visible face of even very dense robot meshes.
        lower = np.ceil(np.clip(triangles.min(axis=1) - 0.5, 0, [self.width, self.height])).astype(
            int
        )
        upper = np.floor(
            np.clip(triangles.max(axis=1) - 0.5, -1, [self.width - 1, self.height - 1])
        ).astype(int)
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        visible = (upper >= lower).all(axis=1) & (np.abs(den) >= 1e-12)
        for ids, triangle, lo, hi, denominator in zip(
            faces[visible],
            triangles[visible],
            lower[visible],
            upper[visible],
            den[visible],
            strict=True,
        ):
            a, b, c = triangle
            yy, xx = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1] + 0.5
            u = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / denominator
            v = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / denominator
            w = 1 - u - v
            depth = 1 / (u / z[ids[0]] + v / z[ids[1]] + w / z[ids[2]])
            part = self.depth[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
            mask = (u >= -1e-9) & (v >= -1e-9) & (w >= -1e-9) & (depth < part)
            part[mask] = depth[mask]
            normal = np.cross(
                vertices[ids[1]] - vertices[ids[0]], vertices[ids[2]] - vertices[ids[0]]
            )
            self.image[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1][mask] = self._shade(normal, rgba)
