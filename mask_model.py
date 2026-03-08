import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image

# Labels map 
# 0 = medical_mask  
# 1 = no_mask       
# 2 = suspicious_mask 

LABEL_MAP = {0: 'medical_mask', 1: 'no_mask', 2: 'suspicious_mask'}

class MaskDetector(nn.Module):
    def __init__(self):
        super(MaskDetector, self).__init__()
        # MobileNetV2 — lighter than EfficientNet, good for fast processing
        self.model = models.mobilenet_v2(pretrained=True)
        
        self.model.classifier[1] = nn.Linear(
            self.model.last_channel, 3
        )

    def forward(self, x):
        return self.model(x)


train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),         # Randomly mirror image
    transforms.ColorJitter(brightness=0.3),   # Randomly adjust brightness
    transforms.RandomRotation(10),             # Randomly rotate ±10 degrees
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def train_mask_model():
    train_data = datasets.ImageFolder('datasets/mask/train', transform=train_transform)
    val_data   = datasets.ImageFolder('datasets/mask/val',   transform=val_transform)

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=32, shuffle=False)

    model = MaskDetector()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(15):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        print(f'Epoch {epoch+1}/15 complete')

    torch.save(model.state_dict(), 'models/mask_model.pth')
    print('✅ Mask model saved!')

def predict_mask(image_path):
    transform = val_transform
    image = Image.open(image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0)

    model = MaskDetector()
    model.load_state_dict(torch.load('models/mask_model.pth'))
    model.eval()

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)
        confidence, predicted = torch.max(probs, 1)

    return {
        'mask_type':  predicted.item(),              # 0, 1, or 2
        'mask_label': LABEL_MAP[predicted.item()],   # human-readable
        'confidence': round(confidence.item(), 2)
    }

if __name__ == '__main__':
    train_mask_model()
    print(predict_mask('test_face.jpg'))
