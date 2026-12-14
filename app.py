import gzip
import torch
from torchvision import transforms
from PIL import Image
import gradio as gr

from model import MyResNet, CIFAR100_CLASSES

WEIGHTS_PATH = "best_model.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MyResNet().to(device)

with open(WEIGHTS_PATH, "rb") as f:
    is_gzip = f.read(2) == b"\x1f\x8b"

if is_gzip:
    with gzip.open(WEIGHTS_PATH, "rb") as f:
        state = torch.load(f, map_location=device, weights_only=True)
else:
    state = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)

model.load_state_dict(state)
model.eval()

MEAN = (0.507, 0.487, 0.441)
STD = (0.267, 0.256, 0.276)
preprocess = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def predict_image(img: Image.Image):
    if img is None:
        return {}
    img = img.convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    top_probs, top_idxs = torch.topk(probs, 5)
    return {CIFAR100_CLASSES[idx]: float(prob) for prob, idx in zip(top_probs, top_idxs)}


demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="Загрузи картинку"),
    outputs=gr.Label(num_top_classes=5, label="Предсказание (Топ-5)"),
    title="CIFAR-100 Image Classifier (Custom ResNet)",
)

if __name__ == "__main__":
    demo.launch()