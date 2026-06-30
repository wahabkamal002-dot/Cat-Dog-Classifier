import os
import torch
import torch.nn as nn
import torch.optim as optim

from training.dataset import get_dataloaders
from training.model_v2 import ImprovedCNN

# ----------------------------
# Device
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# Load Dataset
# ----------------------------
train_loader, val_loader = get_dataloaders(batch_size=32)

# ----------------------------
# Model
# ----------------------------
model = ImprovedCNN().to(device)

# ----------------------------
# Loss & Optimizer
# ----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ----------------------------
# Checkpoint
# ----------------------------
checkpoint_path = "models/model_v2_epoch.pth"

start_epoch = 0

if os.path.exists(checkpoint_path):

    print("📂 Loading previous checkpoint...")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    start_epoch = checkpoint["epoch"] + 1

    print(f"✅ Resuming from Epoch {start_epoch}")

# ----------------------------
# Training
# ----------------------------
num_epochs = 3

print("🔥 Training Version 2 started...")

for epoch in range(start_epoch, num_epochs):

    model.train()

    running_loss = 0.0

    print(f"\n🚀 Epoch {epoch+1} starting...")

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 50 == 0:
            print(f"Batch {batch_idx}, Loss: {loss.item():.4f}")

    train_loss = running_loss / len(train_loader)

    # ----------------------------
    # Validation
    # ----------------------------

    model.eval()

    val_loss = 0.0
    correct = 0
    total = 0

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

    val_loss /= len(val_loader)

    accuracy = 100 * correct / total

    print(f"\n✅ Epoch {epoch+1} Summary")
    print(f"Training Loss   : {train_loss:.4f}")
    print(f"Validation Loss : {val_loss:.4f}")
    print(f"Accuracy        : {accuracy:.2f}%")

    # ----------------------------
    # Save Checkpoint
    # ----------------------------

    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        },
        checkpoint_path,
    )

    print(f"💾 Checkpoint saved -> {checkpoint_path}")

print("\n🎉 Version 2 Training Completed Successfully!")