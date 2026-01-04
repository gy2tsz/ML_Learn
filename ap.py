import matplotlib.pyplot as plt
import numpy as np


def compute_precision_recall(predictions, num_gt):
    """
    predictions: list of (confidence, is_true_positive), sorted by confidence desc
    num_gt: total number of ground truth objects
    """
    tp = 0
    fp = 0
    precisions = []
    recalls = []

    for conf, is_tp in predictions:
        if is_tp:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / num_gt if num_gt > 0 else 0
        precisions.append(precision)
        recalls.append(recall)

    return np.array(precisions), np.array(recalls)


def compute_ap(precisions, recalls):
    """
    Compute Average Precision using the 11-point interpolation (or full area under curve)
    """
    # Option 1: Use all points and integrate (more accurate)
    # Append start and end points
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([1.0], precisions, [0.0]))

    # Make precision monotonically decreasing
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # Find points where recall changes
    idxs = np.where(recalls[1:] != recalls[:-1])[0]

    # Compute AP as area under curve
    ap = 0.0
    for i in idxs:
        ap += (recalls[i + 1] - recalls[i]) * precisions[i + 1]

    return ap


# Example usage:
predictions = [(0.9, True), (0.8, False), (0.7, True), (0.6, True), (0.5, False)]

num_gt = 3  # Total number of ground truth boxes

precisions, recalls = compute_precision_recall(predictions, num_gt)
ap = compute_ap(precisions, recalls)

print(f"Average Precision (AP): {ap:.4f}")

# Optional: Plot precision-recall curve
plt.plot(recalls, precisions, marker="o")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid()
plt.show()
