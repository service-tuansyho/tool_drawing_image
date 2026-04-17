from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
import uuid
import os
import copy

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_MAX_SIZE = 512 if torch.cuda.is_available() else 256

loader = transforms.Compose([
    transforms.Resize((IMAGE_MAX_SIZE, IMAGE_MAX_SIZE)),
    transforms.ToTensor(),
])

unloader = transforms.ToPILImage()

cnn_normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(DEVICE)
cnn_normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(DEVICE)


def create_picasso_style_image(size: int) -> Image.Image:
    style_img = Image.new("RGB", (size, size), "#f0e6d8")
    draw = ImageDraw.Draw(style_img)
    palette = ["#8c4d3f", "#27394e", "#d7b88b", "#2a2925", "#c7897d"]

    for y in range(0, size, 64):
        for x in range(0, size, 64):
            color = palette[((x // 64) + (y // 64)) % len(palette)]
            draw.rectangle([x, y, x + 64, y + 64], fill=color)

    for i in range(0, size, 32):
        line_color = "#1f1f1f" if i % 64 == 0 else "#3a322d"
        draw.line([0, i, size, i], fill=line_color, width=5)
        draw.line([i, 0, i, size], fill=line_color, width=5)

    draw.polygon([size * 0.2, size * 0.1, size * 0.6, size * 0.15, size * 0.45, size * 0.4], fill="#e0ceb8")
    draw.line([size * 0.25, size * 0.15, size * 0.4, size * 0.35], fill="#131212", width=6)
    return style_img


def create_default_style_image(size: int) -> Image.Image:
    style_img = Image.new("RGB", (size, size), "#f5f0e1")
    for y in range(0, size, 32):
        for x in range(0, size, 32):
            if (x + y) % 64 == 0:
                Image.Image.paste(style_img, Image.new("RGB", (32, 32), "#6b4f4f"), (x, y))
    return style_img


def get_style_image(style_name: str) -> Image.Image:
    style_name = style_name.lower().strip()
    if style_name == "picasso":
        return create_picasso_style_image(IMAGE_MAX_SIZE)
    return create_default_style_image(IMAGE_MAX_SIZE)

class Normalization(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.mean = mean.clone().detach().view(-1, 1, 1)
        self.std = std.clone().detach().view(-1, 1, 1)

    def forward(self, img):
        return (img - self.mean) / self.std


def image_loader(image: Image.Image):
    image = loader(image).unsqueeze(0)
    return image.to(DEVICE, torch.float)


def gram_matrix(input_tensor: torch.Tensor):
    b, ch, h, w = input_tensor.size()
    features = input_tensor.view(b * ch, h * w)
    G = torch.mm(features, features.t())
    return G.div(b * ch * h * w)


class ContentLoss(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target.detach()
        self.loss = 0

    def forward(self, input):
        self.loss = nn.functional.mse_loss(input, self.target)
        return input


class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()
        self.loss = 0

    def forward(self, input):
        G = gram_matrix(input)
        self.loss = nn.functional.mse_loss(G, self.target)
        return input


def get_style_model_and_losses(cnn, normalization_mean, normalization_std, style_img, content_img):
    cnn = copy.deepcopy(cnn)
    normalization = Normalization(normalization_mean, normalization_std).to(DEVICE)
    content_losses = []
    style_losses = []

    model = nn.Sequential(normalization)
    i = 0
    content_layers = ["conv_4"]
    style_layers = ["conv_1", "conv_2", "conv_3", "conv_4", "conv_5"]

    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            i += 1
            name = f"conv_{i}"
        elif isinstance(layer, nn.ReLU):
            name = f"relu_{i}"
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = f"pool_{i}"
        elif isinstance(layer, nn.BatchNorm2d):
            name = f"bn_{i}"
        else:
            name = None

        if name:
            model.add_module(name, layer)

        if name in content_layers:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module(f"content_loss_{i}", content_loss)
            content_losses.append(content_loss)

        if name in style_layers:
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature)
            model.add_module(f"style_loss_{i}", style_loss)
            style_losses.append(style_loss)

    for j in range(len(model) - 1, -1, -1):
        if isinstance(model[j], ContentLoss) or isinstance(model[j], StyleLoss):
            break
    model = model[: j + 1]

    return model, style_losses, content_losses


def run_style_transfer(cnn, normalization_mean, normalization_std, content_img, style_img, input_img, num_steps=10):
    model, style_losses, content_losses = get_style_model_and_losses(
        cnn, normalization_mean, normalization_std, style_img, content_img
    )
    optimizer = optim.LBFGS([input_img.requires_grad_()])

    run = [0]
    while run[0] <= num_steps:
        def closure():
            input_img.data.clamp_(0, 1)
            optimizer.zero_grad()
            model(input_img)
            style_score = 0.0
            content_score = 0.0

            for sl in style_losses:
                style_score += sl.loss
            for cl in content_losses:
                content_score += cl.loss

            loss = 1e6 * style_score + 1 * content_score
            loss.backward()

            run[0] += 1
            return loss

        optimizer.step(closure)

    input_img.data.clamp_(0, 1)
    return input_img


@app.post("/api/stylize")
async def stylize_image(file: UploadFile = File(...), style: str = "picasso"):
    filename = f"{uuid.uuid4().hex}_{file.filename}"
    input_path = os.path.join(UPLOAD_DIR, filename)
    output_path = os.path.join(OUTPUT_DIR, filename)

    with open(input_path, "wb") as buffer:
        buffer.write(await file.read())

    image = Image.open(input_path).convert("RGB")
    content_img = image_loader(image)
    style_img = image_loader(get_style_image(style))
    input_img = content_img.clone()

    cnn = models.vgg19(pretrained=True).features.to(DEVICE).eval()
    output = run_style_transfer(cnn, cnn_normalization_mean, cnn_normalization_std, content_img, style_img, input_img, num_steps=10)

    final = unloader(output.squeeze(0).cpu())
    final.save(output_path, format="JPEG", quality=90)

    return {"url": f"/api/result/{filename}"}


@app.get("/api/result/{filename}")
def get_result(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(file_path):
        return {"error": "File not found"}
    return FileResponse(file_path, media_type="image/jpeg")
