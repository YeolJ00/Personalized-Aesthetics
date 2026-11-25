# Scaling Up Personalized Image Aesthetic Assessment via Task Vector Customization [ECCV 2024]

>[Scaling Up Personalized Image Aesthetic Assessment via Task Vector Customization](https://arxiv.org/abs/2407.07176) [ECCV 2024]
>
>Jooyeol Yun and Jaegul Choo
>
>[Project Page](https://yeolj00.github.io/personal-projects/personalized-aesthetics/)
>

## Getting Started

### Prerequisites

- Python 3.8 or higher
- PyTorch 1.10 or higher
- CUDA 11.0 or higher (for GPU acceleration)

### Installation

#### Clone this repository:

```bash
git clone https://github.com/YeolJ00/Personalized-Aesthetics.git
cd Personalized-Aesthetics
```

#### Download Aesthetic Assessment Models

__[2026/11/25]__ Pre-trained checkpoints are now hosted on the Hugging Face Hub at
[YeolJoo/Personalized-Aesthetics](https://huggingface.co/YeolJoo/Personalized-Aesthetics).
They are downloaded automatically when you pass a model name such as `clip_L_3fc_aes` to `load_state_dict`.
To download them all ahead of time:

```bash
pip install huggingface_hub safetensors
huggingface-cli download YeolJoo/Personalized-Aesthetics --include "*.safetensors" --local-dir ./checkpoints
```

Available models: `clip_{B,L}_3fc_{ava,aes,tad,para,koniq,spaq}`.
Use `--clip_model ViT-B-16 --clip_pretrained laion2b_s34b_b88k` for the `clip_B` models
(the default parser settings, `ViT-L-14` / `datacomp_xl_s13b_b90k`, match the `clip_L` models).

~~__[2026/06/10]__ I am planning to send the checkpoints mannually for the time being. Please send an email to blizzard072@kaist.ac.kr so we can figure out a way to send the checkpoints.~~

~~__[2025/03/10]__ New links for pre-trained models are out! 
We have found a new way to safely host the files and now support permanent share links. 
Please use the link below to download the pre-trained models. 
You no longer have to submit a request.~~

~~__[2024/10/22]__ Pre-trained model checkpoints are now available! 
Unfortunately, due to security constraints, we are hosting the files on a private cloud service that does not support permanent share links. 
If you would like access, please submit a request through [this Microsoft form](https://forms.office.com/r/vyxtBDcdcZ), and we will send you a temporary download link.~~

~~*Pre-trained model checkpoints will be available soon. Stay tuned for updates!*~~

### Inference

You can easily use our six pre-trained aesthetic scoring models to assess image aesthetics. Below is a Python example using one of the models:

```python
from PIL import Image
import torch

import utils.parser as parser
from models.iaa import MultiModalIAA
from dataset import DEFAULT_TRANSFORM
from models.checkpoint import load_state_dict

opt = parser.parse_args()
device = torch.device(opt.device)

# Load models
model = MultiModalIAA(opt, device)

# choose any model: a name from the Hub, or a local .safetensors path
model_path = "clip_L_3fc_aes"  # or "./checkpoints/clip_L_3fc_aes.safetensors"

print("Loading checkpoint from {}".format(model_path))
state_dict = load_state_dict(model_path)
model.load_state_dict(state_dict=state_dict, strict=True)

model.to(device)
model.eval()

# open image
img_path = "./assets/nice_image.jpg"
img = Image.open(img_path).convert('RGB')
img = DEFAULT_TRANSFORM(img).unsqueeze(0).to(device)

# forward
pred = model({'img': img}).squeeze(0)
template = torch.arange(1, 11, dtype=torch.float32).to(device)
score = pred@template

print("Predicted score: ", f"{score.item():.2f}")
```

### Training

For training and evaluating on PIAA datasets, please refer to the shell script we provide.

```bash
bash train_piaa.sh
```

## Citation
```bibtex
@inproceedings{yun2024scaling,
  title={Scaling Up Personalized Image Aesthetic Assessment via Task Vector Customization},
  author={Yun, Jooyeol and Choo, Jaegul},
  booktitle={ECCV},
  year={2024},
  url={https://arxiv.org/abs/2407.07176}
}
```
