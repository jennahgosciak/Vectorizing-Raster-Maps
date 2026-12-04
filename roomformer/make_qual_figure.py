"""Side-by-side qualitative figure from Raster2Seq eval.py plots (PR 11 / disagg-evaluation code).

Each row is one test crop: input map | ground truth (OSM label colours) | RoomFormer prediction.
It reads <id>_gt.png, <id>_gt_floorplan_sem.png and <id>_pred_floorplan_sem.png from the eval output folder.

  python make_qual_figure.py EVAL_DIR OUT.png [ids...]
With no ids, it picks the 3 best, 3 median and 3 worst crops by polygon F1 (from result_jsons/, needs --save_pred).
"""
import glob, json, os, sys
import cv2
import numpy as np

d, out, ids = sys.argv[1], sys.argv[2], sys.argv[3:]
if not ids:
    scores = []
    for f in glob.glob(os.path.join(d, "result_jsons", "*.json")):
        r = json.load(open(f))
        scores.append((r.get("room_f1", 0.0), str(int(os.path.basename(f)[:-5]))))
    scores.sort()
    m = len(scores) // 2
    pick = scores[-3:][::-1] + scores[m - 1:m + 2] + scores[:3]
    ids = [i for _, i in pick]
    print("picked (polygon F1, id):", pick)

def load(path, size):
    im = cv2.imread(path)
    if im is None:
        im = np.full((size, size, 3), 255, np.uint8)
        cv2.putText(im, "missing", (10, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)

S, pad = 384, 6
head = np.full((30, 3 * S + 2 * pad, 3), 255, np.uint8)
for k, t in enumerate(["Input map", "Ground truth", "RoomFormer"]):
    cv2.putText(head, t, (k * (S + pad) + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
rows = [head]
for i in ids:
    tiles = [load(os.path.join(d, f"{i}_{n}.png"), S) for n in ("gt", "gt_floorplan_sem", "pred_floorplan_sem")]
    cv2.putText(tiles[0], f"id {i}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    gap = np.full((S, pad, 3), 255, np.uint8)
    rows += [np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]]), np.full((pad, 3 * S + 2 * pad, 3), 255, np.uint8)]
cv2.imwrite(out, np.vstack(rows))
print("saved", out, "with", len(ids), "rows")
