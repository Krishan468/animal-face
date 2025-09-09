# make_dummy_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# Simple CNN (same as before)
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16 * 112 * 112, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = x.view(-1, 16 * 112 * 112)
        x = self.fc1(x)
        return x

# Example breeds (you can change later)
classes = [
    "Gir_Cattle",
    "Sahiwal_Cattle",
    "Murrah_Buffalo",
    "Jaffarabadi_Buffalo"
]

# Create untrained dummy model
model = SimpleCNN(num_classes=len(classes))

# Save checkpoint
checkpoint = {
    "model": model,
    "classes": classes
}

torch.save(checkpoint, "animal_model.pt")
print("Dummy multi-class model saved as animal_model.pt with classes:", classes)
