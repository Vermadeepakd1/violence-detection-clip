import os
import random
from PIL import Image
import torch
import clip
from sklearn.metrics import accuracy_score

device = "cuda" if torch.cuda.is_available() else "cpu"

model, preprocess = clip.load("ViT-B/32", device=device)

labels = [
    "a violent scene with fighting, robbery or accident",
    "a normal peaceful street with no violence"
]

text = clip.tokenize(labels).to(device)

with torch.no_grad():
    text_features = model.encode_text(text)
    text_features /= text_features.norm(dim=-1, keepdim=True)

# CHANGE THIS PATH
test_path = "dataset/Test"

violence_classes = ["Fighting", "Robbery", "RoadAccidents"]
non_violence_classes = ["NormalVideos"]

y_true = []
y_pred = []

def process_folder(folder, label_idx, limit=100):
    files = os.listdir(folder)
    files = random.sample(files, min(limit, len(files)))

    for img_file in files:
        img_path = os.path.join(folder, img_file)

        try:
            image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)

            with torch.no_grad():
                image_features = model.encode_image(image)
                image_features /= image_features.norm(dim=-1, keepdim=True)

                similarity = (image_features @ text_features.T).softmax(dim=-1)
                pred = similarity.argmax().item()

            y_true.append(label_idx)
            y_pred.append(pred)

        except:
            continue


for cls in violence_classes:
    folder = os.path.join(test_path, cls)
    if os.path.exists(folder):
        process_folder(folder, 0)

for cls in non_violence_classes:
    folder = os.path.join(test_path, cls)
    if os.path.exists(folder):
        process_folder(folder, 1)

acc = accuracy_score(y_true, y_pred)
print("Accuracy:", acc)