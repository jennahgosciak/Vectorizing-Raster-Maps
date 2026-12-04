# RoomFormer baseline on the OSM crops

RoomFormer is already inside Raster2Seq: it is the same `main_ddp.py`, run **without `--poly2seq`**. No model code was changed. The scripts here are run from the Raster2Seq repo root.

The trained model (epoch 100, about 628 MB) is not in git. It is in the GCS bucket `gs://vrm-roomformer-weights-515121`.

## Files
- `make_roomformer_init.py`: builds the starting weights from Raster2Seq's `cubicasa5k` checkpoint. It keeps only the parts the two models share (ResNet-50 backbone, input projections, deformable encoder; 378 of 634 tensors). The decoder and heads start fresh. Output: `checkpoints/roomformer_init_from_r2s_cc5k.pth`.
- `train_roomformer_osm.sh`: the training command we used.
- `evaluator_5px.patch`: sets `corner_metric_thresh` from 10 to 5 in Raster2Seq's `evaluations/rplan_eval/Evaluator.py`, the 5 px corner tolerance used for all models at 256 px. Apply in the Raster2Seq repo with `git apply`.
- `make_qual_figure.py`: side-by-side figure (input | ground truth | RoomFormer) from `eval.py --save_pred` output. Usage: `python make_qual_figure.py EVAL_DIR OUT.png [ids...]`.

## Data
Built from this repo at `924429b` with the final crops zip. RoomFormer only predicts closed polygons, so lines are buffered into strips (10.8 px on the 554 px crops, about 5 px at 256):
```
python data_preprocess/create_coco_osm.py --data_root crops \
    --output data/coco_osm_flushing5000_256buf5 --test_prefix flushing --line_buffer_px 10.8
```
This gives 3992 / 498 / 500 train / val / test images and 28 categories (`--semantic_classes=29`).

## Setup (GCP g2-standard-4, 1x L4, Deep Learning VM image)
- `sudo apt-get install -y build-essential unzip libgl1 libglib2.0-0t64`
- Attention op: `cd models/ops && CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 sh make.sh`
- RoomFormer's loss needs `diff_ras`: `cd diff_ras && CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 python setup.py install`, and `diff_ras` must be on `PYTHONPATH`.
- The DLVM image points NCCL at Google's gIB network, so set `NCCL_NET=Socket NCCL_NET_PLUGIN=none`.

## Training
`bash train_roomformer_osm.sh` from the Raster2Seq root. Batch 8, 100 epochs, lr 2e-4 dropping 10x at epoch 80, `--num_polys 120 --num_queries 1920`. About 1.1 s per step, 18.5 GB GPU memory, about 16 hours.

## Flushing test results (500 images, epoch 100, not EMA)
Eval: Raster2Seq `eval.py --dataset_name=osm --min_poly_area 25 --filter_gt_by_area --per_label_eval`, 5 px corner tolerance, IoU > 0.5.

| | Precision | Recall | F1 |
|---|---|---|---|
| Polygons | 0.375 | 0.360 | 0.368 |
| Polygons (+ label) | 0.364 | 0.350 | 0.357 |
| Corners | 0.301 | 0.272 | 0.286 |
| Angles | 0.130 | 0.117 | 0.123 |

room_iou 0.186; room_missing_ratio 0.427. Lines are scored as polygons (the buffered data tags them as polygons), so there are no `line_*` metrics.

Per label (precision / recall): building 0.783 / 0.774, pool 0.685 / 0.679, woods 0.572 / 0.610, sports_field 0.507 / 0.491, path 0.426 / 0.482, cemetery 0.368 / 0.368, park 0.349 / 0.322, water 0.310 / 0.290, railway 0.285 / 0.269, grass 0.278 / 0.173, street 0.259 / 0.195, highway 0.235 / 0.268, wetland 0.103 / 0.077. Zero: plaza, waterway, garden, unknown, recreation, residential, industrial, rail_yard, commercial, beach, library, hospital, educational.

## Validation during training (498 val images)
| Epoch | Polygon P | Polygon R | Polygon F1 |
|---|---|---|---|
| 10 | 0.177 | 0.110 | 0.136 |
| 50 | 0.285 | 0.225 | 0.251 |
| 80 | 0.316 | 0.255 | 0.282 |
| 100 | 0.340 | 0.279 | 0.307 |
