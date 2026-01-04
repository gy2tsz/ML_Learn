import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, datasets, transforms

# step 1: load pretrained model
model = models.resnet18(pretrained=True)

# step 2: modify the last layer
output_channel = 10
model.fc = nn.Linear(model.fc.in_features, output_channel)

# step 3: freeze earlier layers
for m in model.parameters():
    m.requires_grad = False

for m in model.fc.parameters():
    m.requires_grad = True

# step 4: prepare dataset and dataloader
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# load dataset
train_dataset = datasets.CIFAR10(
    root="./data", train=True, transform=transform, download=True
)
val_dataset = datasets.CIFAR10(
    root="./data", train=False, transform=transform, download=True
)

# define dataloader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# step 5: train the model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)


def check_accuracy(model: nn.Module, val_loader: DataLoader):
    model.eval()

    num_correct = 0
    num_samples = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            scores = model(inputs)
            _, pred = scores.max(1)
            num_correct += torch.sum(pred == labels)
            num_samples += labels.size(0)

    accuracy = num_correct / num_samples
    print(f"Accuracy: {accuracy}")


def train(
    model, optimizer, criterion, train_loader, val_loader, epochs, print_every=10
):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            if i % print_every == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss = {running_loss / (i + 1)}")
                check_accuracy(model, val_loader)


epochs = 10
lr = 0.001
optimizer = optim.AdamW(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()
train(model, optimizer, criterion, train_loader, val_loader, epochs)

# step 7: fine-tuning (unfreeze some higher layers or all model)
for m in model.layer4.parameters():
    m.requires_grad = True

train(model, optimizer, criterion, train_loader, val_loader, epochs)
