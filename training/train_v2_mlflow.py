import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import torch.optim as optim

from training.dataset import get_dataloaders
from training.model_v2 import ImprovedCNN

# ------------------------
# Device
# ------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------
# MLflow Setup
# ------------------------
mlflow.set_experiment("Cat_Dog_Classification_V2")

# ------------------------
# Hyperparameters
# ------------------------
batch_size = 32
lr = 0.001
epochs = 3

# ------------------------
# Data
# ------------------------
train_loader, val_loader = get_dataloaders(batch_size=batch_size)

# ------------------------
# Model
# ------------------------
model = ImprovedCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

print("🚀 MLflow Training Started")

with mlflow.start_run(run_name="ImprovedCNN_V2"):

    # log params
    mlflow.log_param("batch_size", batch_size)
    mlflow.log_param("learning_rate", lr)
    mlflow.log_param("epochs", epochs)

    for epoch in range(epochs):

        model.train()
        train_loss = 0.0

        print(f"\nEpoch {epoch+1}/{epochs}")

        for batch_idx, (images, labels) in enumerate(train_loader):

            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f"Batch {batch_idx} Loss: {loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)

        # ---------------- VALIDATION ----------------
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:

                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        accuracy = 100 * correct / total

        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}")
        print(f"Accuracy: {accuracy:.2f}%")

        # log metrics
        mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
        mlflow.log_metric("val_loss", avg_val_loss, step=epoch)
        mlflow.log_metric("accuracy", accuracy, step=epoch)

    # save model
    mlflow.pytorch.log_model(model, "model")

print("✅ MLflow Training Completed")