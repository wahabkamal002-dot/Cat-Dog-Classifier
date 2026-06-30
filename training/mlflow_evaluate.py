import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn

from training.dataset import get_dataloaders
from training.model_v2 import ImprovedCNN

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# MLflow
# -----------------------------
mlflow.set_experiment("Cat_Dog_Classification_V2")

# -----------------------------
# Load Validation Data
# -----------------------------
_, val_loader = get_dataloaders(batch_size=32)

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

criterion = nn.CrossEntropyLoss()

print("✅ Loaded trained model.")

with mlflow.start_run(run_name="Evaluate_Trained_Model"):

    correct = 0
    total = 0
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    avg_loss = val_loss / len(val_loader)
    accuracy = 100 * correct / total

    print(f"Validation Loss : {avg_loss:.4f}")
    print(f"Accuracy        : {accuracy:.2f}%")

    mlflow.log_metric("validation_loss", avg_loss)
    mlflow.log_metric("accuracy", accuracy)

    mlflow.log_param("model", "ImprovedCNN")
    mlflow.log_param("epochs_trained", 3)

    mlflow.pytorch.log_model(
    pytorch_model=model,
    name="trained_model",
    serialization_format="pickle"
)

print("🎉 MLflow logging completed successfully!")