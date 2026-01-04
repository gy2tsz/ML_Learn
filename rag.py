import torch
import torch.nn as nn
import torch.optim as optim
from sentence_transformers import SentenceTransformer, util
from torch.utils.data import DataLoader, Dataset
from torchvision import models, datasets, transforms

# step 1: retrieval component
retriever = SentenceTransformer("all-MiniLM-L6-v2")
knowledge_base = [
    "Cats are domestic animals",
    "Dogs are loyal companies",
    "Birds can fly high in the sky",
    "Fish live under water",
]

knowledge_embeddings = retriever.encode(knowledge_base, convert_to_tensor=True)


def retrieve_context(text_query):
    query_embedding = retriever.encode(text_query, convert_to_tensor=True)
    scores = util.cos_sim(query_embedding, knowledge_embeddings)
    top_idx = int(torch.argmax(scores).item())
    return knowledge_embeddings[top_idx]


# step 2: augmented dataset
class AugmentedDataset(Dataset):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        image, label = self.dataset[item]
        text_query = f"What is the context for label {label}"
        retrieved_context = retrieve_context(text_query)
        return image, retrieved_context, label


transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

train_dataset = AugmentedDataset(
    datasets.CIFAR10(root="./data", train=True, transform=transform, download=True)
)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)


# step 3: modify the model
class RAGModel(nn.Module):
    def __init__(self, base_model, text_embed_dim=384):
        super().__init__()

        self.base_model = base_model
        self.text_fc = nn.Linear(text_embed_dim, 256)
        self.base_model.fc = nn.Linear(base_model.fc.in_features, 256)
        self.classifier = nn.Linear(256, 10)

    def forward(self, image, text_embed):
        image_features = self.base_model(image)
        text_features = self.text_fc(text_embed)
        combined_features = image_features + text_features
        logits = self.classifier(combined_features)
        return logits


base_model = models.resnet18(pretrained=True)
rag_model = RAGModel(base_model)

lr = 0.001
optimizer = optim.AdamW(rag_model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()

epochs = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

rag_model = rag_model.to(device)
for epoch in range(epochs):
    rag_model.train()

    for images, texts, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        texts = retriever.encode(texts, convert_to_tensor=True).to(device)

        logits = rag_model(images, texts)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
