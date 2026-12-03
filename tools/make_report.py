"""Static HTML report of finished test results: a metrics table (with 95% bootstrap intervals), per-label F1,
a grid of test images (input, ground truth, each run's prediction) and the training-curve plots.

Edit RUNS / PLOTS below to pick what goes in. Everything the page needs is copied into the output folder,
so it can be zipped and opened anywhere (open index.html in a browser).

Usage (from the repo root):
  python tools/make_report.py --images 0 16 59 157 253 480
  python tools/make_report.py --num_images 8 --out html_report/results
"""
import argparse
import html
import json
import shutil
from pathlib import Path

# label shown in the report -> eval output folder (results.txt + <id>_pred_floorplan_sem.png)
RUNS = {
    "Colour threshold (baseline)": "eval_outputs/baseline",
    "Small (200 epochs)": "eval_outputs/osm_stage2_queens_4000pretrain_smallv2/test/epoch_200",
    "Tuned (1000 epochs)": "eval_outputs/osm_stage2_queens_4000pretrain_tuned_v3/test/epoch_last",
    "Small, grayscale": "eval_outputs/osm_stage2_queens_4000_gray/test/epoch_gray_last",
    "Tuned, grayscale": "eval_outputs/osm_stage2_queens_4000pretrain_tunedgray/test/epoch_gray_last",
}
# title -> plot file (PDF or PNG)
PLOTS = {
    "Stage 1 losses (tuned)": "plots/osm_stage_queens4000_pretrain_tuned/stage1_losses.pdf",
    "Stage 1 validation scores (tuned)": "plots/osm_stage_queens4000_pretrain_tuned/stage1_metrics.pdf",
    "Stage 2 losses (tuned)": "plots/osm_stage2_queens_4000pretrain_tuned_v3/stage2_losses.pdf",
    "Stage 2 validation scores (tuned)": "plots/osm_stage2_queens_4000pretrain_tuned_v3/stage2_metrics.pdf",
}
METRICS = {  # results.txt key -> column name
    "room_f1": "Polygons", "room_sem_f1": "Polygons + label", "line_f1": "Lines",
    "line_sem_f1": "Lines + label", "all_f1": "All shapes", "all_corner_f1": "All corners",
}

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/coco_osm_fixed", help="COCO dataset (for the input images)")
ap.add_argument("--split", default="test")
ap.add_argument("--images", type=int, nargs="*", help="test image ids for the grid")
ap.add_argument("--num_images", type=int, default=6, help="first N ids, if --images is not given")
ap.add_argument("--out", default="html_report/results")
a = ap.parse_args()

out = Path(a.out)
(out / "img").mkdir(parents=True, exist_ok=True)
results = {name: json.load(open(Path(d) / "results.txt")) for name, d in RUNS.items()}


def copy(src, name):
    """Copy a file into the report folder; returns its relative path, or None if it doesn't exist."""
    src = Path(src)
    if not src.exists():
        return None
    shutil.copy(src, out / "img" / name)
    return f"img/{name}"


def cell(r, key):
    if key not in r or r[key] != r[key]:  # missing or NaN
        return "<td>&ndash;</td>"
    ci = r.get("ci", {}).get(key)
    interval = f"<br><small>[{ci[0]:.3f}, {ci[1]:.3f}]</small>" if ci else ""
    return f"<td>{r[key]:.3f}{interval}</td>"


def f1(p, r):
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


parts = []

# metrics table
rows = "".join(f"<tr><th>{html.escape(n)}</th>{''.join(cell(r, k) for k in METRICS)}</tr>" for n, r in results.items())
parts.append(f"<h2>Test F1</h2><p class=lede>Mean over test images; 95% bootstrap interval below each value.</p>"
             f"<table><tr><th>Run</th>{''.join(f'<th>{c}</th>' for c in METRICS.values())}</tr>{rows}</table>")

# per-label F1 (from precision and recall)
labels = sorted({k[5:] for r in results.values() for k in r.get("per_label", {}) if k.startswith("prec_")})
if labels:
    head = "".join(f"<th>{html.escape(n)}</th>" for n in results)
    body = ""
    for lab in labels:
        tds = ""
        for r in results.values():
            pl = r.get("per_label", {})
            p, rc = pl.get(f"prec_{lab}"), pl.get(f"rec_{lab}")
            ok = p is not None and rc is not None and p == p and rc == rc
            tds += f"<td>{f1(p, rc):.3f}</td>" if ok else "<td>&ndash;</td>"
        body += f"<tr><th>{html.escape(lab)}</th>{tds}</tr>"
    parts.append(f"<h2>F1 per label</h2><table><tr><th>Label</th>{head}</tr>{body}</table>")

# image grid: one row per test image
coco = json.load(open(Path(a.data) / "annotations" / f"{a.split}.json"))
files = {im["id"]: im["file_name"] for im in coco["images"]}
ids = a.images if a.images else sorted(files)[:a.num_images]
first = next(iter(RUNS.values()))
head = "<th>Input</th><th>Ground truth</th>" + "".join(f"<th>{html.escape(n)}</th>" for n in RUNS)
body = ""
for i in ids:
    srcs = [copy(Path(a.data) / a.split / files[i], f"{i}_input.png"),
            copy(Path(first) / f"{i}_gt_floorplan_sem.png", f"{i}_gt.png")]
    for k, d in enumerate(RUNS.values()):
        srcs.append(copy(Path(d) / f"{i}_pred_floorplan_sem.png", f"{i}_pred{k}.png"))
    tds = "".join(f'<td><img src="{s}" loading="lazy"></td>' if s else "<td>missing</td>" for s in srcs)
    body += f"<tr><th>{i}<br><small>{html.escape(files[i])}</small></th>{tds}</tr>"
parts.append(f"<h2>Test images</h2><div class=scroll><table class=grid><tr><th>Image</th>{head}</tr>{body}</table></div>")

# training curves
figs = ""
for k, (title, f) in enumerate(PLOTS.items()):
    s = copy(f, f"plot{k}{Path(f).suffix}")
    if s and s.endswith(".pdf"):
        figs += f'<h3>{html.escape(title)}</h3><object data="{s}" type="application/pdf" class=pdf></object>'
    elif s:
        figs += f'<h3>{html.escape(title)}</h3><img src="{s}" class=plot>'
if figs:
    parts.append(f"<h2>Training curves</h2>{figs}")

style = """
body { margin: 0; font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1d1f23; background: #fbfaf7; }
main { max-width: 1400px; margin: 0 auto; padding: 32px 16px 64px; }
h2 { margin-top: 40px; border-top: 1px solid #e2dfd8; padding-top: 16px; }
.lede, small { color: #5d6470; }
table { border-collapse: collapse; margin: 8px 0 16px; }
th, td { padding: 6px 10px; border-bottom: 1px solid #e2dfd8; text-align: left; vertical-align: top; }
.scroll { overflow-x: auto; }
.grid img { width: 200px; image-rendering: pixelated; display: block; }
.pdf { width: 100%; height: 420px; border: 1px solid #e2dfd8; }
.plot { max-width: 100%; }
"""
page = (f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width'>"
        f"<title>OSM vectorization results</title><style>{style}</style></head><body><main>"
        f"<h1>OSM vectorization results</h1><p class=lede>{a.split} split, {len(files)} images.</p>"
        f"{''.join(parts)}</main></body></html>")
(out / "index.html").write_text(page)
print(f"wrote {out / 'index.html'} ({len(ids)} images, {len(RUNS)} runs)")
