"""Protect unrelated tower geometry when extracting the embedded neon sign (S).

An overbroad removal can silently erase wall/window/mount triangles while leaving
an otherwise valid mesh, so retained triangles and their attributes are compared.
"""
import copy
from collections import Counter

from modeling.slum02 import geometry as g
from modeling.slum02.sleeve_signs import OLD_PARTS, without_old_sign


def test_removes_only_the_three_sign_boxes_and_preserves_other_triangle_data():
    parts = [g.box(name, (i * 3, 5, 0), (1, 4, 0.2), "sign")
             for i, name in enumerate(OLD_PARTS)]
    parts += [g.box("mount", (0, 5, -1), (0.1, 0.1, 2), "steel"),
              g.box("wall", (0, 5, -3), (20, 20, 0.5), "concrete")]
    vertices, indices, retained = [], [], []
    for part in parts:
        offset = len(vertices)
        vertices.extend({"position": dict(zip("xyz", p)), "sentinel": len(vertices) + i,
                         "uvs": [{"$type": "2D", "uv": {"x": i / 7, "y": 0.2}}]}
                        for i, p in enumerate(part.vertices))
        for face in part.faces:
            for tri in ((face[0], face[1], face[2]), (face[0], face[2], face[3])):
                ids = [offset + k for k in tri]
                indices.extend(ids)
                if part.name not in OLD_PARTS:
                    retained.append([vertices[k] for k in ids])
    source = {"vertices": vertices, "submeshes": [{"$type": "trianglesFlat", "vertexIndices": indices}]}
    before = copy.deepcopy(source)
    result, removed = without_old_sign(source, parts)
    assert source == before
    assert removed == Counter({name: 12 for name in OLD_PARTS})
    actual_indices = result["submeshes"][0]["vertexIndices"]
    actual = [[result["vertices"][k] for k in actual_indices[i:i+3]]
              for i in range(0, len(actual_indices), 3)]
    assert actual == retained
    assert len(result["vertices"]) == 16
