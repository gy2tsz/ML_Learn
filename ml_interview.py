import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# 1. Linear regression / Logistic regression / SVM
class LinearRegression(nn.Module):
    w: torch.Tensor
    b: torch.Tensor

    def __init__(self, fea_num):
        super().__init__()
        self.w = nn.Parameter(torch.ones(fea_num, 1))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x @ self.w + self.b

    def fit(self, x, y, lr, num_itr):
        optimizer = torch.optim.SGD(self.parameters(), lr=lr)
        criterion = nn.MSELoss()  # Linear regression
        # criterion = nn.BCEWithLogitsLoss() # Logistic regression
        # criterion = nn.HingeEmbeddingLoss() # SVM

        for _ in range(num_itr):
            y_pred = self.forward(x)
            loss = criterion(y_pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def predict(self, x):
        with torch.no_grad():
            return self.forward(x)  # Linear regression
            # return torch.sigmoid(self.forward(x)) # Logistic regression
            # return torch.sign(self.forward(x)) # SVM


# 2. K-Means
class KMeans:
    centroids: Optional[torch.Tensor] = None

    def fit(self, x, k, num_itr):
        self.centroids = x[torch.randint(0, x.size(0), (k,), device=x.device)]

        for _ in range(num_itr):
            assert self.centroids is not None, "centroids should be initialized"
            dists = torch.cdist(x, self.centroids, p=2)
            groups = torch.argmin(dists, dim=1)

            for grp_idx in range(k):
                mask = groups == grp_idx
                if mask.any():
                    assert self.centroids is not None, "centroids should be initialized"
                    self.centroids[grp_idx] = x[mask].mean(dim=0)

    def predict(self, x):
        with torch.no_grad():
            if self.centroids is None:
                raise RuntimeError("Model has not been fitted yet")

            dists = torch.cdist(x, self.centroids, p=2)
            return torch.argmin(dists, dim=1)


# 3. k-NN
class KNN:
    k: int
    x_train: torch.Tensor
    y_train: torch.Tensor

    def __init__(self, k, x, y):
        self.k = k
        self.x_train = x.float()
        self.y_train = y.float()

    def predict(self, x):
        N = x.size(0)
        dists = torch.cdist(x.float(), self.x_train)
        knn_idx = torch.topk(dists, self.k, dim=1, largest=False).indices
        knn_labels = self.y_train[knn_idx]

        preds = []
        for i in range(N):
            labels = knn_labels[i]
            v, c = torch.unique(labels, return_counts=True)
            preds.append(v[torch.argmax(c)])

        return torch.stack(preds)


# 4. Self attention
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, num_head, embed_dim):
        super().__init__()
        assert (
            embed_dim % num_head == 0
        ), f"embed_dim should be divisible by the num_head"
        self.num_head = num_head
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_head

        self.proj_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.proj_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.proj_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.proj_out = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x, mask: Optional[torch.Tensor] = None):
        L = x.size(1)
        Q = self.proj_q(x).view(-1, L, self.num_head, self.head_dim).transpose(1, 2)
        K = self.proj_k(x).view(-1, L, self.num_head, self.head_dim).transpose(1, 2)
        V = self.proj_v(x).view(-1, L, self.num_head, self.head_dim).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-1, -2)) / self.head_dim**0.5
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        Y = torch.matmul(attn, V)
        Y = Y.transpose(1, 2).contiguous().view(-1, L, self.embed_dim)
        return self.proj_out(Y)


# 5. Batch norm
# alpha are EMA weight parameters for running mean/variance
# Assume inputs (N, C, H, W), output of a conv layer, channels first
# eps is variance adjustment to avoid very low/zero variance
class BatchNorm(nn.Module):
    def __init__(self, num_channels, alpha_mean, alpha_var, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.alpha_mean = alpha_mean
        self.alpha_var = alpha_var
        self.register_buffer("running_mean", torch.zeros(1, num_channels, 1, 1))
        self.register_buffer("running_var", torch.ones(1, num_channels, 1, 1))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x):
        if self.training:
            x_mean = torch.mean(x, dim=(0, 2, 3), keepdim=True)
            x_var = torch.var(x, dim=(0, 2, 3), keepdim=True, unbiased=False)

            self.running_mean = self.running_mean * self.alpha_mean + x_mean * (
                1 - self.alpha_mean
            )
            self.running_var = self.running_var * self.alpha_var + x_var * (
                1 - self.alpha_var
            )

            y = (x - x_mean) / (x_var + self.eps) ** 0.5
            return y * self.gamma + self.beta
        else:
            with torch.no_grad():
                y = (x - self.running_mean) / (self.running_var + self.eps) ** 0.5
                return y * self.gamma + self.beta


# 6. Layer norm
# Assume inputs (N, C, H, W), output of a conv layer, channels first
class LayerNorm(nn.Module):
    def __init__(self, batch_size, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(batch_size, 1, 1, 1))
        self.beta = nn.Parameter(torch.zeros(batch_size, 1, 1, 1))

    def forward(self, x):
        x_mean = torch.mean(x, dim=(1, 2, 3), keepdim=True)
        x_var = torch.var(x, dim=(1, 2, 3), keepdim=True, unbiased=False)
        y = (x - x_mean) / (x_var + self.eps) ** 0.5
        return self.gamma * y + self.beta


# 7. Conv2D
class Conv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, stride, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride

        self.w = nn.Parameter(torch.randn(out_channels, in_channels, *kernel_size))
        self.b = nn.Parameter(torch.randn(1, out_channels, 1)) if bias else None
        self.cache = None

    def forward(self, x):
        B, C, H, W = x.size()
        pH, pW = self.padding
        x_pad = F.pad(x, pad=(pW, pW, pH, pH))
        patches = F.unfold(
            x_pad, kernel_size=self.kernel_size, stride=self.stride
        )  # [B, C * KH * KW, L]
        w_flat = self.w.view(self.out_channels, -1)  # [C_out, C_in * KH * KW]

        out_unfold = torch.einsum("oc,bcl->bol", w_flat, patches)  # [B, C_out, L]
        if self.b is not None:
            out_unfold += self.b

        out_H = (H + 2 * pH - self.kernel_size[0]) // self.stride[0] + 1
        out_W = (W + 2 * pW - self.kernel_size[1]) // self.stride[1] + 1

        out = out_unfold.view(B, self.out_channels, out_H, out_W)
        self.cache = {
            "x_hat": patches,
            "out_unfold": out_unfold,
            "w_flat": w_flat,
            "out_H": out_H,
            "out_W": out_W,
            "H": H,
            "W": W,
        }
        return out

    def backward(self, dout):  # shape: [N, out_channels, H_out, W_out]
        if self.cache is None:
            raise ValueError(
                "Conv2D.backward called before forward (no cached values)."
            )

        # dw = dout @ x.T
        x_hat, out_unfold, weight_flat, H_out, W_out, H, W = self.cache.values()
        dout_reshaped = dout.view(out_unfold.shape)  # shape: [N, out_channels, L]
        dw = torch.einsum("ncl,nkl->ck", dout_reshaped, x_hat).view(
            self.w.shape
        )  # shape: [out_channels, C, kH, kW]

        # dx = w.T @ dout
        pH, pW = self.kernel_size
        dx_unfold = weight_flat.T @ dout_reshaped  # shape: [N, C * kH * kW, L]
        dx = F.fold(
            dx_unfold,
            output_size=(H + 2 * pH, W + 2 * pW),
            kernel_size=self.kernel_size,
            stride=self.stride,
        )

        if pH > 0 or pW > 0:
            dx = dx[:, :, pH : H + pH, pW : W + pW]

        # db
        db = dout.sum(dim=(0, 2, 3)).view(1, -1, 1) if self.b is not None else None

        return dx, dw, db
