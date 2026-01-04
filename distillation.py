import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# define teacher & student models
class TeacherModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.model(x)


class StudentModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.model(x)


def train_teacher(
    teacher, train_loader, criterion, optimizer, teacher_losses, epochs=5
):
    teacher.train()
    for epoch in range(epochs):
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            logits = teacher(images)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        teacher_losses.append(running_loss / len(train_loader))
        print(f"Epoch [{epoch + 1}/{epochs}], teacher loss = {teacher_losses[-1]:.4f}")


# knowledge distillation training loop
def train_student(
    teacher,
    student,
    criterion_ce,
    criterion_kl,
    train_loader,
    optimizer,
    student_losses,
    epochs=5,
    temperature=3.0,
    alpha=0.5,
):
    student.train()
    for epoch in range(epochs):
        running_loss = 0.0

        for images, labels in train_loader:
            # teacher predictions (soft labels)
            with torch.no_grad():
                teacher_logits = teacher(images) / temperature  # soften teacher logits
                teacher_probs = F.softmax(teacher_logits, dim=1)

            # student predictions
            student_raw_logits = student(images)
            student_logits = student_raw_logits / temperature
            """ 
            KL divergence loss requires softmax from teacher and log_softmax from student
            this is how to calculate correct KL divergence
            """
            student_probs = F.log_softmax(student_logits, dim=1)

            # compute loss
            loss_ce = criterion_ce(student_raw_logits, labels)  # standard loss
            loss_kl = criterion_kl(student_probs, teacher_probs)  # distillation loss

            # total loss
            loss = alpha * loss_kl + (1 - alpha) * loss_ce
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        student_losses.append(running_loss / len(train_loader))
        print(f"Epoch [{epoch + 1}/{epochs}], student loss = {student_losses[-1]:.4f}")


# load data
transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ]
)

train_dataset = torchvision.datasets.MNIST(
    root="./data/", train=True, download=True, transform=transform
)
train_loader = DataLoader(dataset=train_dataset, batch_size=32, shuffle=True)

# initialize models
teacher = TeacherModel().to(device)
student = StudentModel().to(device)

# train teacher
teacher_criterion = nn.CrossEntropyLoss()
teacher_optimizer = optim.AdamW(teacher.parameters(), lr=0.01)
teacher_losses = []

train_teacher(
    teacher, train_loader, teacher_criterion, teacher_optimizer, teacher_losses, 100
)
torch.save(teacher.state_dict(), "./train/teacher.pth")

# teacher is pre-trained (simulate this by loading a checkpoint)
# teacher.load_state_dict(torch.load('./train/teacher.pth', map_location=device))
teacher.eval()  # set teacher to evaluation mode


# define student loss and optimizer
criterion_ce = nn.CrossEntropyLoss()  # standard classification loss
criterion_kl = nn.KLDivLoss(reduction="batchmean")  # KL divergence loss
student_optimizer = optim.Adam(student.parameters(), lr=0.001)
student_losses = []

train_student(
    teacher,
    student,
    criterion_ce,
    criterion_kl,
    train_loader,
    student_optimizer,
    student_losses,
    epochs=100,
)
torch.save(student.state_dict(), "./train/student.pth")

plt.figure(figsize=(10, 5))
plt.title("Teacher and Student Loss During Training")
plt.plot(teacher_losses, label="Teacher Loss")
plt.plot(student_losses, label="Student Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()
