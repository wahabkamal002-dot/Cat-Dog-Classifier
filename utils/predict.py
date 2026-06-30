import torch
from PIL import Image
import torchvision.transforms as transforms
from training.model import SimpleCNN

# Load model
checkpoint = torch.load("models/model_epoch.pth", map_location="cpu")

model = SimpleCNN()
model.load_state_dict(checkpoint["model_state"])
model.eval()

# Class names
classes = ["Cat", "Dog"]

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]


if __name__ == "__main__":
    image_path = input("Enter image path: ")
    prediction = predict_image(image_path)
    print(f"\nPrediction: {prediction}")