#!/usr/bin/env python3
"""Make a gloss mask (<model>_gloss.png) for chum by marking regions on a front view.

The mask is a grayscale image in the model's UV layout: white = wet/glossy (eyes, lips),
black = unchanged. chum loads it automatically if it sits next to the .glb.

Step 1 - render a front view with a coordinate grid, to find the regions:
    tools/make_gloss_mask.py objects/head.glb --preview front.png

Step 2 - mark ellipses (in front-view coordinates, 0..1 from the top-left corner) and write the mask:
    tools/make_gloss_mask.py objects/head.glb --ellipse 0.42,0.31,0.035,0.02 --ellipse 0.58,0.31,0.035,0.02

    Each --ellipse is cx,cy,rx,ry[,strength]; strength defaults to 1 (use e.g. 0.5 for lips).
    Only the frontmost surface inside each ellipse is marked, so hair behind it is untouched.

Needs numpy and Pillow. Assumes the model faces +Z with +Y up, as chum shows it at startup.
"""
import argparse
import io
import json
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

COMPONENT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load_glb(path):
    data = open(path, "rb").read()
    off, js, binc = 12, None, None
    while off < len(data):
        length, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + length]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk)
        elif ctype == 0x004E4942:
            binc = chunk
        off += 8 + length

    def accessor(index):
        acc = js["accessors"][index]
        view = js["bufferViews"][acc["bufferView"]]
        dtype = COMPONENT[acc["componentType"]]
        n = COUNT[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", 0)
        itemsize = np.dtype(dtype).itemsize * n
        if stride and stride != itemsize:
            raw = np.frombuffer(binc, np.uint8, acc["count"] * stride, start).reshape(-1, stride)[:, :itemsize]
            return np.ascontiguousarray(raw).view(dtype).reshape(acc["count"], n)
        return np.frombuffer(binc, dtype, acc["count"] * n, start).reshape(acc["count"], n)

    prim = js["meshes"][0]["primitives"][0]
    pos = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
    uv = accessor(prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
    idx = accessor(prim["indices"]).reshape(-1, 3).astype(np.int64)

    material = js["materials"][prim["material"]]
    tex = js["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    view = js["bufferViews"][js["images"][tex["source"]]["bufferView"]]
    start = view.get("byteOffset", 0)
    base = Image.open(io.BytesIO(binc[start: start + view["byteLength"]])).convert("RGB")
    return pos, uv, idx, base


def front_view(pos, uv, base, size):
    """Orthographic front view: color and depth per pixel, by splatting vertices."""
    lo, hi = pos[:, :2].min(0), pos[:, :2].max(0)
    span = (hi - lo).max()
    px = ((pos[:, 0] - lo[0]) / span * (size - 1)).astype(int)
    py = ((hi[1] - pos[:, 1]) / span * (size - 1)).astype(int)  # image y grows downwards

    tex = np.asarray(base)
    tu = np.clip((uv[:, 0] * tex.shape[1]).astype(int), 0, tex.shape[1] - 1)
    tv = np.clip((uv[:, 1] * tex.shape[0]).astype(int), 0, tex.shape[0] - 1)
    colors = tex[tv, tu]

    depth = np.full((size, size), -np.inf)
    image = np.zeros((size, size, 3), np.uint8)
    order = np.argsort(pos[:, 2])  # far to near: nearer vertices overwrite
    depth[py[order], px[order]] = pos[order, 2]
    image[py[order], px[order]] = colors[order]
    return image, depth, px, py


def save_preview(image, path, display=1200):
    # Rendered small (so the vertex splats cover the surface), scaled up for reading
    img = Image.fromarray(image).resize((display, display), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    size = img.width
    for i in range(1, 20):
        t = i / 20
        color = (255, 0, 0) if i % 2 == 0 else (90, 0, 0)
        draw.line([(t * size, 0), (t * size, size)], fill=color, width=1)
        draw.line([(0, t * size), (size, t * size)], fill=color, width=1)
        if i % 2 == 0:
            draw.text((t * size + 2, 2), f"{t:.1f}", fill=(255, 255, 0))
            draw.text((2, t * size + 2), f"{t:.1f}", fill=(255, 255, 0))
    img.save(path)
    print(f"wrote {path} ({size}x{size}); grid lines every 0.05, labels every 0.1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help=".glb file")
    ap.add_argument("--preview", help="write a front view with a coordinate grid to this file")
    ap.add_argument("--ellipse", action="append", default=[], help="cx,cy,rx,ry[,strength] in front-view coords")
    ap.add_argument("--size", type=int, default=2048, help="mask resolution (default 2048)")
    ap.add_argument("--out", help="output file (default: <model>_gloss.png)")
    args = ap.parse_args()

    pos, uv, idx, base = load_glb(args.model)
    view_size = 1024
    image, depth, px, py = front_view(pos, uv, base, view_size)

    if args.preview:
        preview, _, _, _ = front_view(pos, uv, base, 400)
        save_preview(preview, args.preview)
    if not args.ellipse:
        return

    # Frontmost surface depth near each vertex (max over a small neighbourhood, to fill splat gaps)
    pad = 3
    padded = np.pad(depth, pad, constant_values=-np.inf)
    near = np.max([padded[pad + dy: pad + dy + view_size, pad + dx: pad + dx + view_size]
                   for dy in range(-pad, pad + 1) for dx in range(-pad, pad + 1)], axis=0)
    zspan = pos[:, 2].max() - pos[:, 2].min()
    front = pos[:, 2] >= near[py, px] - 0.01 * zspan

    strength = np.zeros(len(pos))
    for spec in args.ellipse:
        values = [float(v) for v in spec.split(",")]
        cx, cy, rx, ry = values[:4]
        s = values[4] if len(values) > 4 else 1.0
        nx, ny = px / (view_size - 1), py / (view_size - 1)
        inside = ((nx - cx) / rx) ** 2 + ((ny - cy) / ry) ** 2 <= 1.0
        strength = np.maximum(strength, np.where(inside & front, s, 0.0))

    tris = idx[(strength[idx] > 0).all(axis=1)]
    print(f"{len(tris)} triangles marked")

    mask = Image.new("L", (args.size, args.size), 0)
    draw = ImageDraw.Draw(mask)
    for tri in tris:
        level = int(255 * strength[tri].min())
        draw.polygon([(uv[v, 0] * args.size, uv[v, 1] * args.size) for v in tri], fill=level)
    # Grow a little past the triangle edges (texture filtering, UV seams), then soften
    mask = mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))

    out = args.out or args.model.rsplit(".", 1)[0] + "_gloss.png"
    mask.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
