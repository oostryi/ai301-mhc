"""All code for the residual / HC / mHC comparison (AI301 bonus).

Sources, in this order (see PLAN.md):
  1. mHC paper, arXiv:2512.24880
  2. HC paper, arXiv:2409.19606
  3. ResNet paper (He et al. 2016) for the CIFAR data setup
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ---------------------------------------------------------------- data

def split_indices(n_images, n_val, seed):
    """Shuffle image positions 0..n_images-1 and cut them into train and val lists.

    A fixed seed gives the same split every run, so all three modes see the same data.
    """
    # a random order of all positions, always the same for the same seed
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n_images, generator=generator).tolist()
    # first n_val positions are validation, the rest are training
    val_indices = order[:n_val]
    train_indices = order[n_val:]
    return train_indices, val_indices


def channel_stats(images):
    """Mean and std of each colour channel, used to normalise the inputs.

    images: uint8 array of shape (N, 32, 32, 3). Returns two tuples of 3 floats.
    """
    # pixel values from 0..255 to 0..1
    pixels = torch.tensor(images, dtype=torch.float32) / 255
    # average over images, height and width, keep the 3 channels
    mean = pixels.mean(dim=(0, 1, 2))
    std = pixels.std(dim=(0, 1, 2))
    return tuple(mean.tolist()), tuple(std.tolist())


def make_loaders(data_dir="data", batch_size=128, n_val=5000, seed=0, num_workers=2):
    """Build CIFAR-100 train / val / test loaders, set up as in He et al. 2016 (CIFAR).

    45k train / 5k val split of the official training set; the 10k test set is used once.
    Training images get padding + random crop + horizontal flip.
    """
    # download once; the training set is opened twice because train and val
    # need different transforms (augmentation only for training)
    train_images = datasets.CIFAR100(data_dir, train=True, download=True)
    train_indices, val_indices = split_indices(len(train_images), n_val, seed)

    # normalisation statistics from the training part only, so val/test stay unseen
    mean, std = channel_stats(train_images.data[train_indices])

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),  # pad 4 px on each side, cut a random 32x32 piece
        transforms.RandomHorizontalFlip(),     # mirror half of the images
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = Subset(datasets.CIFAR100(data_dir, train=True, transform=train_transform), train_indices)
    val_set = Subset(datasets.CIFAR100(data_dir, train=True, transform=eval_transform), val_indices)
    test_set = datasets.CIFAR100(data_dir, train=False, download=True, transform=eval_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, num_workers=num_workers)
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------- adversarial validation

def small_pixel_features(images, size=8):
    """Shrink each image to size x size pixels and flatten it into one row of numbers.

    images: uint8 array (N, 32, 32, 3). Returns a float tensor (N, size * size * 3).
    A simple, fixed description of an image, enough to spot differences in colour and layout.
    """
    # (N, 32, 32, 3) -> (N, 3, 32, 32), the channel-first order torch expects
    pixels = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2) / 255
    # average each 4x4 patch, so 32x32 becomes 8x8
    small = F.adaptive_avg_pool2d(pixels, size)
    # one row of 8 * 8 * 3 = 192 numbers per image
    return small.flatten(start_dim=1)


def adversarial_auc(train_images, test_images, n_per_set=10000, seed=0):
    """Adversarial validation: can a classifier tell training images from test images?

    Labels train = 0 and test = 1, trains logistic regression with 5-fold cross-validation,
    and returns the mean and std of the ROC AUC over the folds.
    AUC about 0.5 means the two sets look alike; well above 0.5 means they differ.
    """
    # the same number of images from each set, so 0.5 is the "can't tell" level
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(len(train_images), generator=generator)[:n_per_set]
    train_features = small_pixel_features(train_images[chosen.numpy()])
    test_features = small_pixel_features(test_images[:n_per_set])

    # stack both sets into one table, with label 0 for train and 1 for test
    features = torch.cat([train_features, test_features]).numpy()
    labels = [0] * len(train_features) + [1] * len(test_features)

    # scale every feature to mean 0 / std 1, then a plain logistic regression
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    # 5 folds, each keeps the 50/50 balance of train and test images
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(model, features, labels, cv=folds, scoring="roc_auc")
    return scores.mean(), scores.std()


# ---------------------------------------------------------------- mHC math

def sinkhorn_knopp(logits, iterations=20):
    """Turn any n x n matrix into a (nearly) doubly stochastic one: entries >= 0, rows and columns sum to 1.

    mHC Eq. 9: start from exp(logits), then repeat "normalise columns, then rows".
    The paper uses 20 iterations (Table 5). The last step is a row step,
    so rows sum to exactly 1 and columns only approximately.
    """
    # exp makes every entry positive
    matrix = torch.exp(logits)
    for _ in range(iterations):
        # divide each column by its sum, so every column sums to 1
        matrix = matrix / matrix.sum(dim=0, keepdim=True)
        # divide each row by its sum, so every row sums to 1
        matrix = matrix / matrix.sum(dim=1, keepdim=True)
    return matrix


def chain_product(matrices):
    """Multiply the residual matrices of consecutive layers into one.

    matrices: list [H_1, H_2, ..., H_L] in layer order.
    Returns H_L @ ... @ H_2 @ H_1, the mapping a signal goes through on the residual path
    from the first layer to the last (mHC §3.1).
    """
    # start from the identity: "no layers yet" changes nothing
    product = torch.eye(matrices[0].shape[0])
    for matrix in matrices:
        # each new layer acts on what the earlier layers produced, so it goes on the left
        product = matrix @ product
    return product


def amax_gain(matrix):
    """Amax Gain Magnitude of a residual matrix (mHC §3.1).

    forward gain  = the largest absolute value of a row sum (how much a signal can grow going forward)
    backward gain = the largest absolute value of a column sum (how much a gradient can grow going back)
    Both are 1 for the identity and for any doubly stochastic matrix.
    """
    # sum each row, take absolute values, keep the largest
    forward_gain = matrix.sum(dim=1).abs().max()
    # same for the columns
    backward_gain = matrix.sum(dim=0).abs().max()
    return forward_gain.item(), backward_gain.item()


# ---------------------------------------------------------------- model

class HyperConnection(nn.Module):
    """The connection around one block, in one of three modes: "residual", "hc" or "mhc".

    It holds the learnable numbers b_pre (n), b_post (n), b_res (n x n) and applies
        block input :  x_in = sum_k H_pre[k] * x_k
        new stream i:  x_i' = sum_j H_res[i, j] * x_j + H_post[i] * F(x_in)
    With n = 1 and every H = 1 this is the plain residual x' = x + F(x).
    """

    def __init__(self, mode, n_streams, layer_index):
        super().__init__()
        self.mode = mode
        # HC Eq. 14: layer l reads from stream (l mod n) at the start
        chosen = layer_index % n_streams

        if mode == "residual":
            # fixed numbers, not learned: H_pre = H_post = H_res = 1 (n must be 1)
            self.register_buffer("b_pre", torch.ones(1))
            self.register_buffer("b_post", torch.ones(1))
            self.register_buffer("b_res", torch.ones(1, 1))
        elif mode == "hc":
            # HC Eq. 14: H_pre one-hot, H_post all ones, H_res identity
            b_pre = torch.zeros(n_streams)
            b_pre[chosen] = 1.0
            self.b_pre = nn.Parameter(b_pre)
            self.b_post = nn.Parameter(torch.ones(n_streams))
            self.b_res = nn.Parameter(torch.eye(n_streams))
        elif mode == "mhc":
            # as close to HC's start as sigmoid / Sinkhorn allow (our choice: +-4)
            b_pre = torch.full((n_streams,), -4.0)
            b_pre[chosen] = 4.0                                  # sigmoid: 0.98 on the chosen stream, 0.02 elsewhere
            self.b_pre = nn.Parameter(b_pre)
            self.b_post = nn.Parameter(torch.zeros(n_streams))  # 2 * sigmoid(0) = exactly 1
            b_res = torch.full((n_streams, n_streams), -4.0)
            b_res.fill_diagonal_(4.0)                            # after Sinkhorn: 0.999 on the diagonal
            self.b_res = nn.Parameter(b_res)
        else:
            raise ValueError(f"unknown mode {mode}")

    def mappings(self):
        """Turn the stored numbers into H_pre, H_post, H_res for the current mode."""
        if self.mode == "mhc":
            # mHC Eq. 8: sigmoid keeps H_pre in 0..1, 2*sigmoid keeps H_post in 0..2,
            # Sinkhorn makes H_res doubly stochastic
            return torch.sigmoid(self.b_pre), 2 * torch.sigmoid(self.b_post), sinkhorn_knopp(self.b_res)
        # residual and HC use the numbers as they are (HC: no constraint at all)
        return self.b_pre, self.b_post, self.b_res

    def forward(self, streams, block):
        """streams: list of n tensors (B, C, H, W). Runs the block and returns the n new streams."""
        H_pre, H_post, H_res = self.mappings()
        n = len(streams)

        # read: the block input is a weighted sum of the streams
        block_input = 0
        for k in range(n):
            block_input = block_input + H_pre[k] * streams[k]

        block_output = block(block_input)

        # write: each new stream mixes the old streams and adds its share of the block output
        new_streams = []
        for i in range(n):
            new_stream = H_post[i] * block_output
            for j in range(n):
                new_stream = new_stream + H_res[i, j] * streams[j]
            new_streams.append(new_stream)
        return new_streams


class Block(nn.Module):
    """The layer function F: pre-activation block (He et al. 2016b), same width in and out.

    F(x) = conv(ReLU(BN(conv(ReLU(BN(x)))))). Nothing is applied on the residual path itself.
    """

    def __init__(self, width):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(width)
        self.conv1 = nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        x = self.conv1(F.relu(self.bn1(x)))
        x = self.conv2(F.relu(self.bn2(x)))
        return x


class Net(nn.Module):
    """Same-width CNN: stem -> copy into n streams -> n_blocks blocks -> sum streams -> classifier.

    mode: "residual" (n = 1), "hc" or "mhc" (n = n_streams). Everything else is identical.
    """

    def __init__(self, mode, n_blocks=32, width=64, n_streams=4, n_classes=100):
        super().__init__()
        # the plain residual network has a single stream
        self.n_streams = 1 if mode == "residual" else n_streams
        # stem: 32x32 image -> width channels at 16x16
        self.stem = nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1, bias=False)
        self.blocks = nn.ModuleList([Block(width) for _ in range(n_blocks)])
        # one connection per block; layer_index decides which stream the block reads at the start
        self.connections = nn.ModuleList(
            [HyperConnection(mode, self.n_streams, layer_index) for layer_index in range(n_blocks)]
        )
        self.final_bn = nn.BatchNorm2d(width)
        self.head = nn.Linear(width, n_classes)

        # He initialisation for the convolutions, as in the ResNet paper
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")

    def forward(self, images):
        x = self.stem(images)
        # HC §2.1: copy the stem output into n streams
        streams = [x] * self.n_streams
        for block, connection in zip(self.blocks, self.connections):
            streams = connection(streams, block)
        # HC §2.1: sum the streams back into one tensor
        x = sum(streams)
        # final norm + classifier: BN -> ReLU -> average over the 16x16 positions -> linear
        x = F.relu(self.final_bn(x))
        x = x.mean(dim=(2, 3))
        return self.head(x)

    def residual_matrices(self):
        """The current H_res of every block, in layer order (for the Amax gain)."""
        matrices = []
        for connection in self.connections:
            H_pre, H_post, H_res = connection.mappings()
            matrices.append(H_res.detach().float().cpu())
        return matrices
