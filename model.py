import torch
import clip
from PIL import Image

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load CLIP
model, preprocess = clip.load("ViT-B/32", device=device)

# Labels (FINAL WORKING VERSION)
labels = [
    "a violent scene with fighting, robbery or accident",
    "a normal peaceful street with no violence"
]

# Encode text once
text = clip.tokenize(labels).to(device)

with torch.no_grad():
    text_features = model.encode_text(text)
    text_features /= text_features.norm(dim=-1, keepdim=True)


def predict(image):
    image = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        similarity = (image_features @ text_features.T).softmax(dim=-1)

    pred = similarity.argmax().item()
    confidence = similarity[0][pred].item()

    return labels[pred], confidence