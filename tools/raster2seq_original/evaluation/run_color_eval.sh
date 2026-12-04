#!/usr/bin/env bash
set -euo pipefail

stage=${1:?Expected stage 1 or 2}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
base="$repo/../Raster2Seq"
fork="$repo/../Raster2Seq-table1-width"
rev=6145acaffa465e7b69d332f13005413be41fcd49

if [[ ! -d "$fork" ]]; then
    git -C "$base" cat-file -e "$rev^{commit}" 2>/dev/null ||
        git -C "$base" fetch origin disagg-evaluation
    git -C "$base" worktree add --detach "$fork" "$rev"
fi
[[ "$(git -C "$fork" rev-parse HEAD)" == "$rev" ]] && git -C "$fork" diff --quiet HEAD || {
    echo "Check the evaluation checkout at $fork" >&2
    exit 1
}

cd "$fork"
export PYTHONPATH="$fork:$repo/data_preprocess:$repo${PYTHONPATH:+:$PYTHONPATH}"
data="$repo/data/coco_osm_buffer"
job="r2s_original_stage$stage"
ckpt="$repo/save_models/$job/checkpoint0199.pth"
out="$repo/eval_outputs/$job/test_color_geom_v1"
[[ -s "$ckpt" ]] || { echo "Missing $ckpt" >&2; exit 1; }

mkdir -p "$(dirname "$out")"
exec 9>"${out}.lock"
flock -n 9 || { echo "Stage $stage evaluation is already running" >&2; exit 1; }

inputs=("$ckpt" "$data/annotations/test.json" "$here/run_color_eval.sh")
case "$stage" in
    1)
        entry="$here/width_stage1.py"
        head=(--semantic_classes=-1)
        inputs+=("$data/annotations/val.json" "$entry")
        ;;
    2)
        entry="$fork/eval.py"
        classes=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["categories"])+1)' \
            "$data/annotations/train.json")
        head=(--semantic_classes="$classes" --per_token_sem_loss --per_label_eval)
        inputs+=("$data/annotations/train.json")
        ;;
    *) exit 2 ;;
esac

if [[ -s "$out/table_rows.tex" && -s "$out/results.txt" ]]; then
    sha256sum --status -c "$out/inputs.sha256" || {
        echo "Saved results have different inputs: $out" >&2
        exit 1
    }
    cat "$out/table_rows.tex"
    exit 0
fi

tmp=$(mktemp -d "${out}.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

python -u "$entry" --dataset_name=osm --dataset_root "$data" --eval_set test \
    --checkpoint "$ckpt" --output_dir "$tmp" --input_channels 3 \
    --image_size 256 --poly2seq --seq_len 512 --num_bins 32 \
    --row_tolerance 0.08 --converter_version v3 --disable_poly_refine \
    --dec_attn_concat_src --use_anchor --ema4eval --filter_gt_by_area \
    --min_poly_area 25 --line_buffer_px 10.8 --iou_thres 0.5 \
    --batch_size 1 --num_workers 0 --save_pred \
    --plot_pred '' --plot_gt '' --plot_density '' "${head[@]}"

python - "$tmp" "$data/annotations/test.json" <<'PY'
import json, math, sys
from pathlib import Path

out = Path(sys.argv[1])
test = json.loads(Path(sys.argv[2]).read_text())
ids = {im["id"] for im in test["images"]}
if any(a.get("geom_type") != "polygon" or a.get("source_geom_type") not in ("line", "polygon")
       for a in test["annotations"]):
    raise SystemExit("Expected buffered color annotations with source_geom_type.")
if len(ids) != 500 or len(test["images"]) != 500 or {int(f.stem) for f in (out / "jsons").glob("*.json")} != ids:
    raise SystemExit("Expected predictions for all 500 Flushing images.")

r = json.loads((out / "results.txt").read_text())
rows = []
for label, stat in (("Precision", "prec"), ("Recall", "rec"), ("F1", "f1")):
    cells = []
    for m in ("all_corner", "angles", "all", "room", "line"):
        key = f"{m}_{stat}"
        v, (lo, hi) = r[key], r["ci"][key]
        if not all(map(math.isfinite, (v, lo, hi))):
            raise ValueError(f"Undefined metric {key}")
        cells.append(f"{v:.2f} [{lo:.2f}, {hi:.2f}]")
    model = r"\multirow{3}{*}{\textit{Raster2Seq (Original)}}" if stat == "prec" else ""
    rows.append(" & ".join([model, label, *cells]) + r" \\")
(out / "table_rows.tex").write_text("\n".join(rows) + "\n")
PY

sha256sum -- "${inputs[@]}" > "$tmp/inputs.sha256"
mv -T -- "$tmp" "$out"
cat "$out/table_rows.tex"
