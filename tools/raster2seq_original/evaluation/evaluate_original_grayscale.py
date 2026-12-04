import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageChops


repo = Path.cwd()
out = Path(__file__).resolve().parent
gray = repo / "data/coco_osm_buffer_grayscale"
eval_dir = repo / "tools/raster2seq_original/evaluation"


def find_checkpoints():
    candidates = set()
    for folder in repo.glob("save_models*"):
        if folder.is_dir():
            candidates.update(folder.glob("*/checkpoint0199.pth"))
            candidates.update(folder.rglob("checkpoint0199.pth"))

    found = {1: {}, 2: {}}
    for path in sorted(candidates):
        path = path.resolve()
        try:
            state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        except RuntimeError as error:
            if "mmap" not in str(error).lower():
                raise
            state = torch.load(path, map_location="cpu", weights_only=False)

        args = state.get("args")
        epoch = state.get("epoch")
        del state
        if args is None or epoch != 199:
            continue

        cfg = args if isinstance(args, dict) else vars(args)
        train_data = Path(str(cfg.get("dataset_root", ""))).expanduser()
        job = f"{path} {cfg.get('job_name', '')}".lower()
        is_gray = (
            re.search(r"gr[ae]y", train_data.name, re.I)
            or train_data.resolve() == gray.resolve()
            or cfg.get("grayscale")
            or cfg.get("greyscale")
        )
        if not is_gray or "original" not in job or cfg.get("geom_classes"):
            continue
        if "semantic_classes" not in cfg:
            continue

        stage = 1 if int(cfg["semantic_classes"]) == -1 else 2
        found[stage][path] = (int(cfg["input_channels"]), train_data)

    selected = {}
    for stage, matches in found.items():
        if len(matches) != 1:
            paths = "\n".join(str(p) for p in matches) or "(none)"
            sys.exit(
                f"Found {len(matches)} grayscale Original Stage {stage} checkpoints "
                f"under {repo}/save_models*:\n{paths}"
            )
        path, (channels, train_data) = next(iter(matches.items()))
        if channels not in (1, 3):
            sys.exit(f"Unexpected input_channels={channels} in {path}")
        selected[stage] = (path, channels)
        print(f"Stage {stage} checkpoint: {path}")
        print(f"Stage {stage} training data: {train_data}")
    return selected


def grayscale_runner(source, channels):
    # Reuse the working color evaluator, including its Stage 1 validation rule.
    settings = [
        ("coco_osm_buffer", "GRAY_DATA", {"data", "dataset_root", "data_root"}),
        ("checkpoint0199.pth", "GRAY_CKPT", {"ckpt", "checkpoint", "checkpoint_path"}),
        ("test_color_geom_v1", "GRAY_OUT", {"out", "output", "output_dir", "out_dir"}),
    ]
    assignment = re.compile(
        r"""(?m)(^|[; \t])([A-Za-z_][A-Za-z0-9_]*)=("[^"\n]*"|'[^'\n]*'|[^;\s#]+)"""
    )
    for marker, env_name, names in settings:
        matches = []
        for match in assignment.finditer(source):
            line_start = source.rfind("\n", 0, match.start()) + 1
            if source[line_start:match.start()].lstrip().startswith("#"):
                continue
            if match[2].lower() in names:
                matches.append(match)
        direct = [m for m in matches if marker in m[3]]
        matches = direct or matches
        if marker not in source or len(matches) != 1 or matches[0][3].startswith("$("):
            sys.exit(f"Could not identify {env_name} in the VM's color evaluation script.")
        start, end = matches[0].span(3)
        source = source[:start] + '"${' + env_name + '}"' + source[end:]

    if channels == 1:
        source, count = re.subn(
            r"(--input_channels(?:=|[ \t]+))3\b", r"\g<1>1", source
        )
        if not count:
            sys.exit("Could not locate the input-channel setting for the 1-channel checkpoint.")
    return source.replace("Starting color Original", "Starting grayscale Original")


def prepare_inputs(view, annotations, splits, channels):
    view.mkdir(parents=True)
    (view / "annotations").symlink_to(annotations, target_is_directory=True)
    if (gray / "train").is_dir():
        (view / "train").symlink_to(gray / "train", target_is_directory=True)

    mode = "RGB" if channels == 3 else "L"
    for split, images in splits.items():
        for item in images:
            relative = Path(split) / item["file_name"]
            src, dest = gray / relative, view / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as im:
                if im.size != (item["width"], item["height"]):
                    sys.exit(f"Image dimensions do not match the annotations: {src}")
                r, g, b = im.convert("RGB").split()
                if ImageChops.difference(r, g).getbbox() or ImageChops.difference(g, b).getbbox():
                    sys.exit(f"Found a color image in the grayscale dataset: {src}")
                if im.mode == mode:
                    dest.symlink_to(src)
                else:
                    im.convert(mode).save(dest)
    return view


driver = eval_dir / "run_color_eval.sh"
if not driver.is_file():
    markers = ("test_color_geom_v1", "coco_osm_buffer", "checkpoint0199.pth")
    matches = [p for p in eval_dir.glob("*.sh") if all(m in p.read_text() for m in markers)]
    if len(matches) != 1:
        sys.exit(f"Could not find the working test_color_geom_v1 evaluator in {eval_dir}")
    driver = matches[0]

checkpoints = find_checkpoints()
source = driver.read_text()
runners = {
    stage: grayscale_runner(source, channels)
    for stage, (_, channels) in checkpoints.items()
}

annotations = repo / "data/coco_osm_buffer/annotations"
if not (annotations / "test.json").is_file():
    annotations = gray / "annotations"
splits = {
    split: json.loads((annotations / f"{split}.json").read_text())["images"]
    for split in ("val", "test")
}

print(f"Evaluator: {driver}")
print(f"Grayscale images: {gray}")
print(f"Ground truth: {annotations}")
print(f"Validation crops: {len(splits['val'])} | Test crops: {len(splits['test'])}")
print(f"Results: {out}")

with tempfile.TemporaryDirectory(prefix=".gray-inputs-", dir=out) as temp:
    inputs = {}
    for stage, (checkpoint, channels) in checkpoints.items():
        if channels not in inputs:
            view = Path(temp) / str(channels) / gray.name
            inputs[channels] = prepare_inputs(view, annotations, splits, channels)

        stage_out = out / f"stage{stage}"
        env = dict(
            os.environ,
            GRAY_DATA=str(inputs[channels]),
            GRAY_CKPT=str(checkpoint),
            GRAY_OUT=str(stage_out),
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        with tempfile.NamedTemporaryFile("w", suffix=".sh", dir=eval_dir) as runner:
            runner.write(runners[stage])
            runner.flush()
            print(f"\nStarting grayscale Original Stage {stage}", flush=True)
            subprocess.run(["bash", runner.name, str(stage)], cwd=repo, env=env, check=True)

        table = stage_out / "table_rows.tex"
        print(f"\nOriginal Grayscale Stage {stage}")
        print(table.read_text(), flush=True)

print("Both grayscale evaluations finished.", flush=True)
