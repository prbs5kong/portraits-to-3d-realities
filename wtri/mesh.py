"""Write the head as a coloured triangle mesh."""
import numpy as np
import torch
from skimage.measure import marching_cubes


@torch.no_grad()
def save_mesh(generator, w, path, size=256, level=10.):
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

    vertices = np.zeros(len(points), [('xyz', '<f4', 3), ('rgb', 'u1', 3)])
    vertices['xyz'], vertices['rgb'] = points, color
    triangles = np.zeros(len(faces), [('n', 'u1'), ('index', '<i4', 3)])
    triangles['n'], triangles['index'] = 3, faces[:, ::-1]
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(points)}']
    header += [f'property float {c}' for c in 'xyz'] + [f'property uchar {c}' for c in ('red', 'green', 'blue')]
    header += [f'element face {len(faces)}', 'property list uchar int vertex_indices', 'end_header', '']
    with open(path, 'wb') as f:
        f.write('\n'.join(header).encode() + vertices.tobytes() + triangles.tobytes())
