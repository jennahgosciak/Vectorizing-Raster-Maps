"""How often ground-truth polygons overlap another polygon drawn in the same colour (like test image 16,
flushing_04517: park, sports_field and grass all one green), so they can't be told apart in the image.

For each polygon: its colour = the most common pixel colour inside it. Two polygons with different labels
are "stacked" if they overlap (intersection >= --overlap of the smaller one) and have the same colour.

Usage: python _scratch/check_stacked_shapes.py data/coco_osm_fixed --split test
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

ap = argparse.ArgumentParser()
ap.add_argument("data", type=Path)
ap.add_argument("--split", default="test")
ap.add_argument(
    "--overlap", type=float, default=0.5, help="intersection / smaller polygon's area"
)
ap.add_argument("--min_area", type=float, default=25)
a = ap.parse_args()

d = json.load(open(a.data / "annotations" / f"{a.split}.json"))
names = {c["id"]: c["name"] for c in d["categories"]}
by_image = {}
for x in d["annotations"]:
    if (
        x.get("source_geom_type", x.get("geom_type")) != "line"
        and x["area"] >= a.min_area
    ):
        by_image.setdefault(x["image_id"], []).append(x)


def main_color(arr, pts):
    m = np.zeros(arr.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    px = arr[m.astype(bool)]
    if len(px) == 0:
        return None
    vals, counts = np.unique(px, axis=0, return_counts=True)
    return tuple(vals[counts.argmax()])


def find(parent, k):
    while parent[k] != k:
        k = parent[k]
    return k


pairs, images, n_polys, n_stacked = Counter(), [], 0, set()
bounds = (
    []
)  # per image: share of polygons recoverable if each stacked group yields only one
for im in d["images"]:
    anns = by_image.get(im["id"], [])
    arr = np.array(Image.open(a.data / a.split / im["file_name"]).convert("RGB"))
    shapes = []
    for x in anns:
        pts = np.asarray(x["segmentation"][0], float).reshape(-1, 2)
        poly = Polygon(pts).buffer(0)
        shapes.append((x["id"], x["category_id"], poly, main_color(arr, pts)))
    n_polys += len(shapes)
    found, parent = [], {s[0]: s[0] for s in shapes}
    for i, (id1, c1, p1, col1) in enumerate(shapes):
        for id2, c2, p2, col2 in shapes[i + 1 :]:
            if c1 == c2 or col1 is None or col1 != col2:
                continue
            small = min(p1.area, p2.area)
            if small > 0 and p1.intersection(p2).area / small >= a.overlap:
                pairs[tuple(sorted((names[c1], names[c2])))] += 1
                n_stacked.update((id1, id2))
                found.append(f"{names[c1]}+{names[c2]}")
                parent[find(parent, id1)] = find(parent, id2)
    if shapes:  # groups of stacked polygons (connected pairs) count as one shape each
        bounds.append(len({find(parent, s[0]) for s in shapes}) / len(shapes))
    if found:
        images.append((im["id"], im["file_name"], Counter(found)))

print(
    f"{a.split}: {len(images)} / {len(d['images'])} images have stacked same-colour polygons; "
    f"{len(n_stacked)} / {n_polys} polygons are involved"
)
print(
    f"recall upper bound (mean per image, as eval.py averages): {np.mean(bounds):.3f}"
)
print("\nlabel pairs (count of overlapping pairs):")
for (l1, l2), n in pairs.most_common():
    print(f"  {l1} + {l2}: {n}")
print("\nimages with the most pairs:")
for iid, f, c in sorted(images, key=lambda t: -sum(t[2].values()))[:15]:
    print(f"  {iid} {f}: {dict(c)}")
