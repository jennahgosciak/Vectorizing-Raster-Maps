import json
import runpy
from pathlib import Path

import cv2
import numpy as np
import torch
import engine as e
from datasets.poly_data import TokenType

native_score = e.evaluate_floor


def profile(points, band):
    """Estimate width and length from the outline's area and perimeter."""
    p = np.asarray(points, np.float32)
    area = cv2.contourArea(p)
    half_p = cv2.arcLength(p, True) / 2
    length = (half_p + np.sqrt(max(0, half_p**2 - 4 * area))) / 2
    if area <= 0 or length <= 0:
        return np.inf, 0.0
    width = area / length
    return width / band, length / width


def fit_rule(path, radius):
    val = json.loads(path.read_text())
    sizes = {im["id"]: max(im["width"], im["height"]) for im in val["images"]}
    features, labels = [], []

    for a in val["annotations"]:
        if a.get("iscrowd", 0):
            continue
        scale = 256 / sizes[a["image_id"]]
        p = (np.asarray(a["segmentation"][0]).reshape(-1, 2) * scale).astype(np.int32)
        line = {"line": True, "polygon": False}[a["source_geom_type"]]
        if len(p) >= 3 and e._keep_condition(p, int(line), {1}, 25):
            features.append(profile(p, 2 * radius * scale))
            labels.append(line)

    y = np.asarray(labels, dtype=bool)
    if not y.any() or y.all():
        raise ValueError("Validation needs both lines and polygons.")
    w, aspect = np.asarray(features).T
    best = -1

    for cap in (1.0, 1.25, 1.5):
        for ratio in (2.0, 3.0, 4.0):
            pred = (w <= cap) & (aspect >= ratio)
            f1 = [
                2 * np.count_nonzero((pred == k) & (y == k)) /
                (np.count_nonzero(pred == k) + np.count_nonzero(y == k))
                for k in (False, True)
            ]
            score = float(np.mean(f1))
            if score > best:
                best, rule = score, (cap, ratio)

    return {"width_multiplier": rule[0], "min_aspect": rule[1],
            "validation_outline_macro_f1": best}


def token_groups(seq):
    points = []
    for token in [*seq, TokenType.eos.value]:
        if isinstance(token, (int, np.integer)):
            if points:
                yield np.asarray(points, np.float32)
                points = []
            if token in (-1, TokenType.eos.value):
                break
        else:
            points.append(token)


def score_width(model, name, loader, device, out, **opts):
    ds = loader.dataset
    radius = e.LINE_BUFFER_PX
    rule = fit_rule(Path(ds.root).parent / "annotations/val.json", radius)
    print("Stage 1 validation rule", rule, flush=True)

    # Ground-truth geometry for scoring. The COCO files on disk stay intact.
    coco = ds.coco
    for a in coco.dataset["annotations"]:
        if a.get("geom_type") != "polygon":
            raise ValueError("Stage 1 expects buffered outlines.")
        a["category_id"] = {"polygon": 0, "line": 1}[a["source_geom_type"]]
    coco.createIndex()
    image_ids = (ds.ids[i] for i in loader.sampler)

    class GeometryOutput:
        def eval(self):
            model.eval()

        def forward_inference(self, samples):
            output = model.forward_inference(samples)
            labels = []
            for seq, image in zip(output["gen_out"], samples, strict=True):
                meta = coco.imgs[next(image_ids)]
                size = image.shape[-1]
                band = 2 * radius * size / max(meta["width"], meta["height"])
                row = []
                for group in token_groups(seq):
                    kind = 0
                    if len(group) >= 3:
                        w, aspect = profile(np.rint(group * (size - 1)), band)
                        kind = int(w <= rule["width_multiplier"] and aspect >= rule["min_aspect"])
                    row.extend([kind] * (len(group) + 1))
                labels.append(row)

            # Supply the geometry IDs in the format Jennah's scorer reads.
            width = max([1] + [len(row) for row in labels])
            scores = np.zeros((len(labels), width, 3), np.float32)
            for i, row in enumerate(labels):
                if row:
                    scores[i, np.arange(len(row)), row] = 1
            output["pred_room_logits"] = torch.from_numpy(scores)
            return output

    opts.update(semantic_rich=True, per_token_sem_loss=False, per_label=False)
    native_score(GeometryOutput(), name, loader, device, out, **opts)

    path = Path(out) / "results.txt"
    raw = json.loads(path.read_text())
    keys = [f"{m}_{s}" for m in ("all_corner", "angles", "all", "room", "line")
            for s in ("prec", "rec", "f1")]
    result = {k: raw[k] for k in keys}
    result.update(ci={k: raw["ci"][k] for k in keys}, geometry_rule=rule,
                  geometry_ids={"0": "polygon", "1": "line"}, images=len(ds))
    path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    e.evaluate_floor = score_width
    runpy.run_path(str(Path(e.__file__).with_name("eval.py")), run_name="__main__")
