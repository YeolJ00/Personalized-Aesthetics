'''
Convert training checkpoints (.pth with model/optimizer/scaler/args) into
weights-only .safetensors files.

usage: python convert_to_safetensors.py work_dir/*.pth --out_dir checkpoints
'''
import argparse
import os

import torch
from safetensors.torch import save_file

META_KEYS = ["clip_model", "clip_pretrained", "model_type", "hidden_dim", "num_classes", "prediction_type"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out_dir", default="checkpoints")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for path in args.inputs:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = {k: v.detach().clone().contiguous() for k, v in ckpt["model"].items()}
        train_args = vars(ckpt.get("args", {})) if "args" in ckpt else {}
        metadata = {k: str(train_args[k]) for k in META_KEYS if k in train_args}

        out = os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0] + ".safetensors")
        save_file(state_dict, out, metadata=metadata)
        print(f"{path} -> {out} {metadata}")


if __name__ == "__main__":
    main()
