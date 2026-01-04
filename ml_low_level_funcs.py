import torch
import torch.nn.functional as F


def affine_forward(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
    cache = (x, w, b)
    return x @ w + b, cache


def affine_backward(dout: torch.Tensor, cache):
    x, w, b = cache
    dx = dout @ w.T
    dw = x.T @ dout
    db = dout.sum(dim=0)
    return dx, dw, db


def relu_forward(x: torch.Tensor):
    cache = x
    return torch.maximum(x, torch.tensor(0.0)), cache


def relu_backward(dout: torch.Tensor, cache):
    x = cache
    return dout * (x > 0)


def softmax(x: torch.Tensor):
    p = torch.exp(x - x.max(dim=1, keepdim=True)[0])
    p /= p.sum(dim=1, keepdim=True)
    return p


def cross_entropy_loss(y_pred: torch.Tensor, y: torch.Tensor):
    N = len(y)
    eps = 1e-8
    loss = -torch.log(y_pred[range(N), y] + eps).sum() / N
    y_pred[range(N), y] -= 1
    dout = y_pred / N
    return loss, dout


def batch_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, param):
    # shape of gamma and beta is (num_features,)
    N, D = x.size()

    mode = param["mode"]
    eps = param.get("eps", 1e-5)
    momentum = param.get("momentum", 0.9)
    running_mean = param.get("running_mean", torch.zeros(D, dtype=x.dtype))
    running_var = param.get("running_var", torch.zeros(D, dtype=x.dtype))

    if mode == "train":
        mean = x.mean(dim=0)
        var = x.var(dim=0)
        std = torch.sqrt(var + eps)
        x_hat = (x - mean) / std
        out = x_hat * gamma + beta

        running_mean = running_mean * momentum + mean * (1 - momentum)
        running_var = running_var * momentum + var * (1 - momentum)

        param["running_mean"] = running_mean
        param["running_var"] = running_var
    else:
        out = (x - running_mean) / torch.sqrt(running_var + eps) * gamma + beta

    return out


def layer_norm(x: torch.Tensor, gamma, beta):
    N, D = x.size()

    mean = x.mean(dim=1, keepdim=True)
    var = x.var(dim=1, keepdim=True)
    eps = 1e-5
    std = torch.sqrt(var + eps)
    out = (x - mean) / std * gamma + beta
    return out


def dropout_forward(x: torch.Tensor, param):
    mode = param["mode"]
    p = param.get("p", 0.9)
    mask = None

    if mode == "train":
        mask = torch.rand(*x.size()) < p / p
        out = x * mask
    else:
        out = x

    return out, mask


def dropout_backward(dout: torch.Tensor, mask):
    return dout * mask


def conv_2d_forward(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, pad, stride):
    N, C, H, W = x.size()
    KC, _, KH, KW = w.size()

    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1

    x_pad = F.pad(x, pad, "constant")
    kernel = w.view(KC, -1).T
    out = torch.zeros(N, OH, OW, KC)

    for i in range(N):
        for j in range(OH):
            for k in range(OW):
                xp = x_pad[
                    i, :, j * stride : j * stride + KH, k * stride : k * stride + KW
                ].flatten()
                out[i, j, k] = xp @ kernel + b

    return out.moveaxis(-1, 1)


def sigmoid(z):
    return 1 / (1 + torch.exp(-z))


def bce_loss(pred, y):
    epislon = 1e-8
    n = len(y)
    loss = -sum(
        y[i, 0] * torch.log(pred[i, 0] + epislon)
        + (1 - y[i, 0]) * torch.log(1 - pred[i, 0] + epislon)
        for i in range(n)
    )
    dout = pred[range(n), y] - 1
    return loss, dout


def nms(boxes, scores, iou_threshold):
    """
    Performs non-maximum suppression (NMS) on the boxes.

    Args:
        boxes (Tensor[N, 4]): boxes to perform NMS on, in (x1, y1, x2, y2) format
        scores (Tensor[N]): scores for each box
        iou_threshold (float): IoU threshold for overlapping

    Returns:
        keep (List[int]): indices of boxes to keep
    """
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    _, order = scores.sort(descending=True)

    keep = []

    while order.numel() > 0:  # order is 1d tensor
        i = order[0].item()
        keep.append(i)

        if order.numel() == 1:
            break

        xx1 = torch.max(x1[i], x1[order[1:]])
        yy1 = torch.max(y1[i], y1[order[1:]])
        xx2 = torch.min(x2[i], x2[order[1:]])
        yy2 = torch.min(y2[i], y2[order[1:]])

        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter)
        inds = (iou <= iou_threshold).nonzero(as_tuple=False).view(-1)

        order = order[inds + 1]  # +1 because we skipped index 0

    return keep
