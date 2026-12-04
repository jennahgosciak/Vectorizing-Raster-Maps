#!/usr/bin/env bash
# Train RoomFormer on the OSM crops. Run from the Raster2Seq repo root (RoomFormer = main_ddp.py without --poly2seq).
# Needs: diff_ras built and on PYTHONPATH, and checkpoints/roomformer_init_from_r2s_cc5k.pth from make_roomformer_init.py.
# Rerunning the same command resumes from the last 5-epoch checkpoint.
set -e
DATA=${DATA:-~/vectorizing-raster-maps/data/coco_osm_flushing5000_256buf5}
OUT=${OUT:-~/vectorizing-raster-maps/save_models}
EPOCHS=${EPOCHS:-100}
export NCCL_NET=Socket NCCL_NET_PLUGIN=none     # needed on the GCP Deep Learning VM image
export PYTHONPATH=~/vectorizing-raster-maps:$(pwd)/diff_ras:$PYTHONPATH

WANDB_MODE=disabled torchrun --nproc_per_node=1 --master_port=14160 main_ddp.py \
  --dataset_name=waffle --dataset_root="$DATA" --semantic_classes=29 --disable_wd_as_line \
  --job_name=roomformer_osm_256 --output_dir "$OUT" \
  --input_channels=3 --image_size 256 --batch_size 8 --num_workers 4 \
  --num_polys 120 --num_queries 1920 \
  --start_from_checkpoint checkpoints/roomformer_init_from_r2s_cc5k.pth \
  --resume "$OUT/roomformer_osm_256/checkpoint.pth" \
  --epochs $EPOCHS --lr_drop $((EPOCHS*4/5)) \
  --ckpt_every_epoch 5 --eval_every_epoch 10 2>&1 | tee -a ~/roomformer_train.log
