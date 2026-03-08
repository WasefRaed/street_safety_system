import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image
import os

# ─────────────────────────────────────────────────────────────
# PART 1: Define the Model
# Uses ResNet18 — lightweight and fast, good for action/pose
# ─────────────────────────────────────────────────────────────
class FightDetector(nn.Module):
    def __init__(self):
        super(FightDetector, self).__init__()
        self.model = models.resnet18(weights='DEFAULT')
        
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────────────────────
# PART 2: Image transforms
# ─────────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ─────────────────────────────────────────────────────────────
# PART 3: Training
# ─────────────────────────────────────────────────────────────
def train_fight_model():
    train_data = datasets.ImageFolder(
        'datasets/poses/train', transform=train_transform
    )
    val_data = datasets.ImageFolder(
        'datasets/poses/val', transform=val_transform
    )

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=32, shuffle=False)

    print(f"Classes: {train_data.classes}")
    print(f"Training images: {len(train_data)}")
    print(f"Validation images: {len(val_data)}")

    model = FightDetector()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(15):
        model.train()
        total_loss = 0

        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/15 | Loss: {avg_loss:.4f}")

    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/fight_model.pth')
    print("✅ Fight model saved!")


# ─────────────────────────────────────────────────────────────
# PART 4: Predict on a new image
# ─────────────────────────────────────────────────────────────
def predict_fight(image_path):
    image = Image.open(image_path).convert('RGB')
    tensor = val_transform(image).unsqueeze(0)

    model = FightDetector()
    model.load_state_dict(torch.load('models/fight_model.pth'))
    model.eval()

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)
        confidence, predicted = torch.max(probs, 1)


    label_map = {0: "aggressive", 1: "normal"}

    return {
        "fight_detected": bool(predicted.item() == 0),
        "confidence":     round(confidence.item(), 2)
    }


if __name__ == '__main__':
    train_fight_model()