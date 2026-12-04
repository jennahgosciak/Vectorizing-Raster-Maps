"""Simple scrollable HTML page of predict.py outputs: one row per image with the input, the predicted room map and
the predicted floorplan side by side (plus the semantic attention plot, if sem_attn/<name>_sem_attn.png exists).

Writes index.html into the folder itself with relative links, so nothing is copied; open it in a browser or zip the
folder to share.

Usage:
  python tools/make_gallery.py eval_outputs/<job>/test/epoch_last/predict/<job>
"""
import argparse
import html
from pathlib import Path

PANELS = {"input": "{}.png", "predicted room map": "{}_pred_room_map.png", "predicted floorplan": "{}_pred_floorplan.png",
          "semantic attention": "sem_attn/{}_sem_attn.png"}

ap = argparse.ArgumentParser()
ap.add_argument("folder", type=Path, help="predict.py output folder")
a = ap.parse_args()

# input images are the .png files without a _pred_ / _sem_attn suffix
names = sorted(f.stem for f in a.folder.glob("*.png") if "_pred_" not in f.stem and "_sem_attn" not in f.stem)
rows = ""
for name in names:
    cells = ""
    for title, pattern in PANELS.items():
        path = pattern.format(name)
        if (a.folder / path).exists():
            cells += f'<figure><img src="{html.escape(path)}" loading="lazy"><figcaption>{title}</figcaption></figure>'
    rows += f'<section><h2>{html.escape(name)}</h2><div class="row">{cells}</div></section>'

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(a.folder.name)}</title>
<style>
body {{ font-family: sans-serif; margin: 20px; background: #fafafa; }}
section {{ margin-bottom: 28px; }}
h2 {{ font-size: 15px; margin: 0 0 6px; }}
.row {{ display: flex; gap: 10px; overflow-x: auto; }}
figure {{ margin: 0; }}
img {{ height: 300px; border: 1px solid #ddd; background: white; }}
figcaption {{ font-size: 12px; color: #555; }}
</style></head>
<body><h1>{html.escape(a.folder.name)} ({len(names)} images)</h1>
{rows}
</body></html>
"""
(a.folder / "index.html").write_text(page)
print(f"wrote {a.folder / 'index.html'} ({len(names)} images)")
