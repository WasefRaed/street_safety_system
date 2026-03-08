import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image

# ─────────────────────────────────────────────────────────────
# PART 1: Define the Model
# ─────────────────────────────────────────────────────────────
class FireDetector(nn.Module):
    def __init__(self):
        super(FireDetector, self).__init__()
        # Load EfficientNet 
        self.model = models.efficientnet_b0(pretrained=True)

        num_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(num_features, 2)

    def forward(self, x):
        return self.model(x)

# ─────────────────────────────────────────────────────────────
# PART 2: Image Preprocessing
# ─────────────────────────────────────────────────────────────

transform = transforms.Compose([
    transforms.Resize((224, 224)),   # Resize to 224x224 pixels
    transforms.ToTensor(),           # Convert image to numbers (0.0–1.0)
    transforms.Normalize(            # Normalize colors (standard formula)
        mean=[0.485, 0.456, 0.406],  # These numbers come from ImageNet
        std=[0.229, 0.224, 0.225]    # They're the same for all pretrained models
    )
])

# ─────────────────────────────────────────────────────────────
# PART 3: Training
# ─────────────────────────────────────────────────────────────
def train_fire_model():

    train_data = datasets.ImageFolder('datasets/fire/train', transform=transform)
    val_data   = datasets.ImageFolder('datasets/fire/val',   transform=transform)


    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=32, shuffle=False)

    model = FireDetector()

    
    criterion = nn.CrossEntropyLoss()


    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Train for 10 epochs (10 full passes through all training data)
    for epoch in range(10):
        model.train()  # Put model in training mode
        total_loss = 0

        for images, labels in train_loader:
            optimizer.zero_grad()               # Reset old gradients
            outputs = model(images)             # Model predicts
            loss = criterion(outputs, labels)   # Calculate error
            loss.backward()                     # Calculate what to fix
            optimizer.step()                   # Apply the fix
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f'Epoch {epoch+1}/10 | Loss: {avg_loss:.4f}')
        

    
    torch.save(model.state_dict(), 'models/fire_model.pth')
    print('✅ Fire model saved!')

# ─────────────────────────────────────────────────────────────
# PART 4: Using the Trained Model (Prediction)
# ─────────────────────────────────────────────────────────────
def predict_fire(image_path):
    image = Image.open(image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0)  

    model = FireDetector()
    model.load_state_dict(torch.load('models/fire_model.pth'))
    model.eval()  

    with torch.no_grad():  
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)  
        confidence, predicted = torch.max(probs, 1)

    return {
        'fire_detected': bool(predicted.item() == 0),
        'confidence':    round(probs[0][predicted].item(), 2)
    }


if __name__ == '__main__':
    train_fire_model()

