"""Export an MJCF model's group-2 visual meshes for the pose viewer."""

from pathlib import Path

import mujoco
import numpy as np
import trimesh


def export(model_path: Path, output: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    scene = trimesh.Scene()
    axis = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    rotation = np.empty(9, dtype=float)
    for index in range(model.ngeom):
        body = int(model.geom_bodyid[index])
        if body == 0 or int(model.geom_group[index]) != 2:
            continue
        if int(model.geom_type[index]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mesh_id = int(model.geom_dataid[index])
        start_vertex, start_face = (
            int(model.mesh_vertadr[mesh_id]),
            int(model.mesh_faceadr[mesh_id]),
        )
        vertices = model.mesh_vert[start_vertex : start_vertex + model.mesh_vertnum[mesh_id]]
        faces = model.mesh_face[start_face : start_face + model.mesh_facenum[mesh_id]]
        mujoco.mju_quat2Mat(rotation, model.geom_quat[index])
        body_vertices = vertices @ rotation.reshape(3, 3).T + model.geom_pos[index]
        mesh = trimesh.Trimesh(vertices=body_vertices @ axis.T, faces=faces, process=False)

        material = int(model.geom_matid[index])
        rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[index]
        color = np.round(rgba * 255).astype(np.uint8)
        mesh.visual = trimesh.visual.TextureVisuals(  # type: ignore[no-untyped-call]
            material=trimesh.visual.material.PBRMaterial(  # type: ignore[no-untyped-call]
                baseColorFactor=color, metallicFactor=0.12, roughnessFactor=0.65
            )
        )
        name = f"{model.body(body).name}__visual{index}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    if not scene.geometry:
        raise ValueError(f"No visual meshes in group 2 of {model_path}")
    payload = trimesh.exchange.gltf.export_glb(  # type: ignore[no-untyped-call]
        scene, include_normals=True
    )
    with output.open("xb") as handle:
        handle.write(payload)
