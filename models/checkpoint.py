import os

import torch
from safetensors.torch import load_file

HF_REPO_ID = "YeolJoo/Personalized-Aesthetics"


def resolve_checkpoint(name_or_path):
    '''
    Accepts a local file path (.safetensors or legacy .pth) or a model name such as
    "clip_L_3fc_aes", which is downloaded from the Hugging Face Hub.
    '''
    if os.path.isfile(name_or_path):
        return name_or_path
    from huggingface_hub import hf_hub_download
    filename = os.path.basename(name_or_path)
    if not filename.endswith(".safetensors"):
        filename = os.path.splitext(filename)[0] + ".safetensors"
    return hf_hub_download(HF_REPO_ID, filename)


def load_state_dict(name_or_path):
    path = resolve_checkpoint(name_or_path)
    if path.endswith(".safetensors"):
        return load_file(path, device="cpu")
    return torch.load(path, map_location="cpu", weights_only=False)["model"]
