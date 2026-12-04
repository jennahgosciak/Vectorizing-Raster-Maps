"""Keep only the parts of a Raster2Seq checkpoint that RoomFormer shares (ResNet backbone, input projections,
deformable encoder) and save them as a RoomFormer starting point. The decoder and heads are different models,
so they start fresh. Run from ~/Raster2Seq:  python make_roomformer_init.py [out.pth]"""
import sys
import torch
from raster2seq_hub import download_checkpoint

src = download_checkpoint("cubicasa5k")              # the checkpoint tools/train_osm.sh starts Raster2Seq from
out = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/roomformer_init_from_r2s_cc5k.pth"
ckpt = torch.load(src, map_location="cpu")
sd = ckpt.get("ema") or ckpt["model"]                 # prefer the EMA weights if saved
sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
keep = ("backbone.", "input_proj.", "transformer.encoder.", "transformer.level_embed")
kept = {k: v for k, v in sd.items() if k.startswith(keep)}
print(f"kept {len(kept)} of {len(sd)} tensors "
      f"({sum(v.numel() for v in kept.values()) / 1e6:.1f}M of {sum(v.numel() for v in sd.values()) / 1e6:.1f}M params)")
import os; os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
torch.save({"model": kept}, out)
print("saved", out)
