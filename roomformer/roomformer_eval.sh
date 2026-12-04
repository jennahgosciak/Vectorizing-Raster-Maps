##!/usr/bin/env bash
# Predict + evaluate RoomFormer
ulimit -n "$(ulimit -Hn)"
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
SPLIT=test
DATA=/share/garg/jrg377/coco_osm_fixed
FOLDER=/share/garg/jrg377/roomformer_checkpoint
JOB="roomformer"

## job epoch
CKPT="$FOLDER/checkpoint0099.pth"

# initialize model
MODEL=(--dataset_name=osm --semantic_classes=29 \
    --input_channels=3 --image_size 256 --batch_size 8 --num_workers 4 \
  --num_polys 120 --num_queries 1920)

python ../Raster2Seq/eval.py --checkpoint "$CKPT" --dataset_root "$DATA" \
--eval_set "$SPLIT" --converter_version v3 --output_dir "eval_outputs/$JOB" "${MODEL[@]}" --filter_gt_by_area --min_poly_area 25 --per_label_eval