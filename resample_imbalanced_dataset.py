from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler, Dataset
from collections import Counter

# Best practices:
# ✔ WeightedRandomSampler
# ✔ Strong data augmentation
# ✔ Weighted CrossEntropy
# ✔ Monitor per-class metrics (F1 / Recall)

transforms = transforms.Compose(
    [
        transforms.RandomCrop(32, pad_if_needed=True, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
    ]
)

dataset = datasets.ImageFolder(root="path/to/data", transform=transforms)


# Option 1: Using WeightedRandomSampler to oversample minority classes
def get_weighted_random_sampler(dataset) -> "WeightedRandomSampler":
    """
    Create a WeightedRandomSampler for imbalanced datasets.
    Args:
        dataset (torchvision.datasets): The dataset to create the sampler for.
    Returns:
        torch.utils.data.WeightedRandomSampler: The sampler for the dataset.
    """
    targets = dataset.targets
    counter = Counter(targets)
    num_samples = len(dataset)
    class_weights = {cls: num_samples / count for cls, count in counter.items()}
    weights = [class_weights[target] for target in targets]
    sampler = WeightedRandomSampler(
        weights, num_samples=num_samples, replacement=True
    )  # have to add random augmentation in transofrms to avoid overfitting
    return sampler


def get_dataloader_with_sampler(dataset, sampler, batch_size=32) -> "DataLoader":
    """
    Create a DataLoader with the given sampler.
    Args:
        dataset (torchvision.datasets): The dataset to load.
        sampler (torch.utils.data.WeightedRandomSampler): The sampler to use.
        batch_size (int): The batch size for the DataLoader.
    Returns:
        torch.utils.data.DataLoader: The DataLoader with the sampler.
    """
    dataloader = DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True
    )
    return dataloader


# Option 2: Overwirte dataset to duplicate minority class samples
class OversampledDataset(Dataset):
    def __init__(self, dataset):
        """
        Create an oversampled dataset by duplicating minority class samples.
        Args:
            dataset (torchvision.datasets): The original dataset.
        """
        self.dataset = dataset
        self.targets = dataset.targets
        counter = Counter(self.targets)
        max_count = max(counter.values())

        self.indices = []
        for cls, count in counter.items():
            cls_indices = [i for i, target in enumerate(self.targets) if target == cls]
            self.indices.extend(cls_indices * (max_count // count))
            self.indices.extend(cls_indices[: max_count % count])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


# Option 3: Undersample majority class samples
class UndersampledDataset(Dataset):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
        self.targets = dataset.targets
        counter = Counter(self.targets)
        min_count = min(counter.values())

        self.indices = []
        for cls in counter.keys():
            cls_indices = [i for i, target in enumerate(self.targets) if target == cls]
            self.indices.extend(cls_indices[:min_count])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]


# Option 4: combine with loss weighting
def get_weights_for_loss(dataset) -> "list":
    """
    Get class weights for loss function to handle imbalanced datasets.
    Args:
        dataset (torchvision.datasets): The dataset to compute class weights for.
    Returns:
        list: A list of class weights.
    """
    targets = dataset.targets
    counter = Counter(targets)
    num_samples = len(dataset)
    class_weights = [num_samples / counter[i] for i in range(len(counter))]
    return class_weights
