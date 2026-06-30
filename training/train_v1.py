import torch
import torch.nn as nn
import torch.optim as optim
import os

from training.model import SimpleCNN
from training.dataset import get_dataloaders

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# DATA
# =========================
train_loader, val_loader = get_dataloaders()

# =========================
# MODEL
# =========================
model = SimpleCNN().to(device)

# =========================
# LOSS + OPTIMIZER
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================
# CHECKPOINT SETUP
# =========================
os.makedirs("models", exist_ok=True)
checkpoint_path = "models/model_epoch.pth"

start_epoch = 0
num_epochs = 3

# =========================
# LOAD CHECKPOINT (RESUME)
# =========================
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    start_epoch = checkpoint["epoch"] + 1
    print(f"🔄 Resuming training from epoch {start_epoch}")

# =========================
# TRAINING LOOP
# =========================
print("🔥 Training started...")

for epoch in range(start_epoch, num_epochs):

    print(f"\n🚀 Epoch {epoch + 1} starting...")

    model.train()
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        # forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 50 == 0:
            print(f"Batch {batch_idx}, Loss: {loss.item():.4f}")

    avg_loss = running_loss / len(train_loader)
    print(f"✅ Epoch [{epoch + 1}] Loss: {avg_loss:.4f}")

   # =========================
# SAVE CHECKPOINT (FORCED SAFE SAVE)
# =========================
checkpoint_data = {
    "epoch": epoch,
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict()
}

save_path = os.path.join("models", "model_epoch.pth")

torch.save(checkpoint_data, save_path)

print(f"💾 CHECKPOINT SAVED at epoch {epoch + 1} -> {save_path}")