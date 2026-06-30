from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
import torch
from torchvision import transforms

from training.model_v2 import ImprovedCNN

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(title="Cat vs Dog Classifier")

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load Model
# -----------------------------
model = ImprovedCNN().to(device)

checkpoint = torch.load(
    "models/model_v2_epoch.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state"])
model.eval()

# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

classes = ["Cat", "Dog"]

# -----------------------------
# Home Route
# -----------------------------
@app.get("/")
def home():
    return {"message": "Cat vs Dog Classifier API is running!"}

# -----------------------------
# Prediction Route
# -----------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        prediction = torch.argmax(outputs, dim=1).item()

    return {
        "prediction": classes[prediction]
    }