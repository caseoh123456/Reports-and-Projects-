import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Dataset, Subset
from collections import Counter
import numpy as np
from sklearn.metrics import classification_report
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
simclr_transform = transforms.Compose([
    transforms.RandomResizedCrop(128),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
class SimCLRDataset(Dataset):
    def __init__(self, root_dir, transform):
        self.dataset = datasets.ImageFolder(root_dir)
        self.transform = transform
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, _ = self.dataset[idx]
        xi = self.transform(img)
        xj = self.transform(img)
        return xi, xj
class SimCLR(nn.Module):
    def __init__(self):
        super(SimCLR, self).__init__()
        self.encoder = models.resnet18(pretrained=False)
        num_features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Linear(512, 128)
        )
    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        return z
def nt_xent_loss(z_i, z_j, temperature=0.5):
    batch_size = z_i.size(0)
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)
    representations = torch.cat([z_i, z_j], dim=0)  # 2N x D
    similarity_matrix = torch.matmul(representations, representations.T)
    mask = torch.eye(2 * batch_size, dtype=torch.bool).to(device)
    similarity_matrix = similarity_matrix.masked_fill(mask, -1e9)
    similarity_matrix = similarity_matrix / temperature
    labels = torch.arange(batch_size).to(device)
    labels = torch.cat([labels + batch_size, labels], dim=0)
    loss = F.cross_entropy(similarity_matrix, labels)
    return loss
simclr_dataset = SimCLRDataset("dataset", simclr_transform)
subset_size = int(0.4 * len(simclr_dataset))
indices = torch.randperm(len(simclr_dataset))[:subset_size]
simclr_subset = Subset(simclr_dataset, indices)
simclr_loader = DataLoader(
    simclr_subset,
    batch_size=8,
    shuffle=True,
    drop_last=True
)
simclr_model = SimCLR().to(device)
optimizer = optim.Adam(simclr_model.parameters(), lr=1e-3)
print("\nStarting Self-Supervised Pretraining...")
for epoch in range(3):
    simclr_model.train()
    total_loss = 0
    for xi, xj in simclr_loader:
        xi, xj = xi.to(device), xj.to(device)
        zi = simclr_model(xi)
        zj = simclr_model(xj)
        loss = nt_xent_loss(zi, zj)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Pretrain Epoch {epoch+1}, Loss: {total_loss:.4f}")
torch.save(simclr_model.encoder.state_dict(), "simclr_encoder.pth")
print("Self-supervised pretraining complete!")
print("\nStarting Fine-Tuning for Diagnosis...")
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
full_dataset = datasets.ImageFolder("dataset")
print("Class distribution:", Counter(full_dataset.targets))
print("Class names:", full_dataset.classes)
train_size = int(0.8 * len(full_dataset))
indices = torch.randperm(len(full_dataset))
train_indices = indices[:train_size]
val_indices = indices[train_size:]
train_dataset = Subset(
    datasets.ImageFolder("dataset", transform=train_transform),
    train_indices
)
val_dataset = Subset(
    datasets.ImageFolder("dataset", transform=val_transform),
    val_indices
)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
model = models.resnet18(pretrained=False)
model.load_state_dict(torch.load("simclr_encoder.pth"), strict=False)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 3)
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
epochs = 4
for epoch in range(epochs):
    model.train()
    running_loss = 0
    correct = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels)
    train_acc = correct.double() / len(train_dataset)
    print(f"Fine-Tune Epoch {epoch+1}/4")
    print(f"Loss: {running_loss:.4f}")
    print(f"Training Accuracy: {train_acc:.4f}")
model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
print("\nValidation Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(all_labels, all_preds))
torch.save(model.state_dict(), "final_model.pth")
print("\nTraining Complete!")