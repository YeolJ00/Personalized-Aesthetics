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

# Local .safetensors / .pth path, or a model name downloaded from the Hugging Face Hub:
# clip_{B,L}_3fc_{ava,aes,tad,para,koniq,spaq}
model_path = "clip_L_3fc_aes"

print("Loading checkpoint from {}".format(model_path))
state_dict = load_state_dict(model_path)
model.load_state_dict(state_dict=state_dict, strict=True)

model.to(device)
model.eval()

# open image
img_path = "./assets/nice_image.jpg"
# img_path = "./assets/not_so_nice_image.jpg"
img = Image.open(img_path).convert('RGB')
img = DEFAULT_TRANSFORM(img).unsqueeze(0).to(device)

# forward
pred = model({'img': img}).squeeze(0)
template = torch.arange(1, 11, dtype=torch.float32).to(device)
score = pred@template

print("Predicted score: ", f"{score.item():.2f}")