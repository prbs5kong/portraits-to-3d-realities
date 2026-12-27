"""The head as a coloured triangle mesh, written as .ply or .glb."""
import json

import numpy as np
import torch
from skimage.measure import marching_cubes


@torch.no_grad()
def head_mesh(generator, w, size=256, level=10.):
    """Corner points (N, 3), their colours (N, 3) as uint8 and triangles (M, 3). y points up, and the face looks along +z."""
    net, planes = generator.eg3d, generator.planes(w)
    half = net.rendering_kwargs['box_warp'] / 2

    def query(points, what):
        return torch.cat([net.renderer.run_model(planes, net.decoder, p[None], p[None], net.rendering_kwargs)[what][0]
                          for p in points.split(1 << 18)])

    axis = torch.linspace(-half, half, size, device=w.device)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).view(-1, 3)
    density = query(grid, 'sigma').view(size, size, size)
    edge = size * 30 // 256      # cut off the outer part of the volume ...
    solid = density[edge:-edge, edge:-edge, edge:-edge] > level
    surface = (solid * torch.arange(solid.shape[2], device=w.device)).amax(2)     # seen from the front
    back = edge + max(0, surface.min().item() - 3)      # ... and everything behind the backdrop
    inside = torch.zeros_like(density)
    inside[edge:-edge, edge:-edge, back:-edge] = 1
    points, faces, _, _ = marching_cubes((density * inside).cpu().numpy(), level)
    points = (points / (size - 1) * 2 - 1) * half
    color = query(torch.tensor(points, device=w.device).float(), 'rgb')[:, :3]
    color = (color.clamp(0, 1) * 255).round().byte().cpu().numpy()
    return points.astype('<f4'), color, faces[:, ::-1].astype('<i4')


def save_ply(mesh, path):
    points, color, faces = mesh
    vertices = np.zeros(len(points), [('xyz', '<f4', 3), ('rgb', 'u1', 3)])
    vertices['xyz'], vertices['rgb'] = points, color
    triangles = np.zeros(len(faces), [('n', 'u1'), ('index', '<i4', 3)])
    triangles['n'], triangles['index'] = 3, faces
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(points)}']
    header += [f'property float {c}' for c in 'xyz'] + [f'property uchar {c}' for c in ('red', 'green', 'blue')]
    header += [f'element face {len(faces)}', 'property list uchar int vertex_indices', 'end_header', '']
    with open(path, 'wb') as f:
        f.write('\n'.join(header).encode() + vertices.tobytes() + triangles.tobytes())


def save_glb(mesh, path):
    """glTF, for web viewers and Blender. The colours are shown as they are, without extra light, because they contain the light of the photo."""
    points, color, faces = mesh
    linear = np.where(color <= 10, color / 255 / 12.92, ((color / 255 + .055) / 1.055) ** 2.4)      # glTF wants linear colours
    rgba = np.full((len(color), 4), 65535, '<u2')
    rgba[:, :3] = (linear * 65535).round()
    blocks, views, start = [points.tobytes(), rgba.tobytes(), faces.astype('<u4').tobytes()], [], 0
    for block, target in zip(blocks, (34962, 34962, 34963)):      # two blocks of vertex data, then the triangles
        views.append(dict(buffer=0, byteOffset=start, byteLength=len(block), target=target))
        start += len(block)
    head = json.dumps(dict(
        asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
        extensionsUsed=['KHR_materials_unlit'], materials=[dict(extensions=dict(KHR_materials_unlit={}))],
        meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, COLOR_0=1), indices=2, material=0)])],
        buffers=[dict(byteLength=start)], bufferViews=views, accessors=[
            dict(bufferView=0, componentType=5126, count=len(points), type='VEC3', min=points.min(0).tolist(), max=points.max(0).tolist()),
            dict(bufferView=1, componentType=5123, count=len(points), type='VEC4', normalized=True),
            dict(bufferView=2, componentType=5125, count=faces.size, type='SCALAR')])).encode()
    head += b' ' * (-len(head) % 4)
    with open(path, 'wb') as f:
        f.write(b'glTF' + np.array([2, 28 + len(head) + start, len(head)], '<u4').tobytes() + b'JSON' + head)
        f.write(np.array([start], '<u4').tobytes() + b'BIN\0' + b''.join(blocks))
