import torch


def iou(box1: torch.Tensor, box2: torch.Tensor):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    x_overlap = (min(x1 + w1, x2 + w2) - max(x1, x2)).clamp(min=0)
    y_overlap = (min(y1 + h1, y2 + h2) - max(y1, y2)).clamp(min=0)
    area_inter = x_overlap * y_overlap
    area_union = w1 * h1 + w2 * h2 - area_inter

    return area_inter / area_union


def eval_yolo(gt, pred, iou_thres=0.5):
    classes = ["dog", "cat"]
    cm = torch.zeros(len(classes) + 1, len(classes) + 1)

    for p in pred:
        p_box, p_cls = p
        matched = False
        for g in gt:
            g_box, g_cls = g
            if p_cls == g_cls and iou(p_box, g_box) >= iou_thres:
                cm[classes.index(g_cls)][classes.index(p_cls)] += 1
                matched = True
                break
        if not matched:
            cm[-1][classes.index(p_cls)] += 1

    for g in gt:
        g_box, g_cls = g
        matched = False
        for p in pred:
            p_box, p_cls = p
            if p_cls == g_cls and iou(p_box, g_box) >= iou_thres:
                cm[classes.index(g_cls)][classes.index(p_cls)] += 1
                matched = True
                break
        if not matched:
            cm[classes.index(g_cls)][-1] += 1

    precisions = torch.tensor(
        [cm[i][i] / cm[i][-1] for i in range(len(classes))]
    ).float()
    recalls = torch.tensor([cm[i][i] / cm[-1][i] for i in range(len(classes))]).float()
    f1_scores = 2 * precisions * recalls / (precisions * recalls)

    return cm, precisions, recalls, f1_scores


"""
confusion matrix for semantic segmentation
"""


class SegmentationConfusionMatrix:
    def __init__(self, num_class):
        self.num_class = num_class
        self.matrix = torch.zeros(num_class, num_class)

    """
    gt: N x H x W
    pred: N x C x H x W
    """

    def process_batch(self, gt, pred) -> None:
        N, C, H, W = pred.size()
        pred = torch.argmax(pred, 1)

        # implementation 1
        for i in range(C):
            for j in range(C):
                self.matrix[i][j] = (gt == i and pred == j).sum()

        # implementation 2
        for i in range(N):
            for j in range(H):
                for k in range(W):
                    self.matrix[pred[i, j, k]][pred[i, j, k]] += 1

        self.matrix = self.matrix // N

    def jaccard_iou(self):
        i = 0
        u = 0

        for c in range(self.num_class):
            i += self.matrix[c][c]
            u += self.matrix[c].sum() + self.matrix[:, c].sum() - i

        return i / u

    def dice(self):
        i = 0
        u = 0

        for c in range(self.num_class):
            i += self.matrix[c][c]
            u += self.matrix[c].sum() + self.matrix[:, c].sum()

        return 2 * i / u
