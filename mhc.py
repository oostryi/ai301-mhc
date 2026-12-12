"""All code for the residual / HC / mHC comparison (AI301 bonus).

Sources, in this order (see PLAN.md):
  1. mHC paper, arXiv:2512.24880
  2. HC paper, arXiv:2409.19606
  3. ResNet paper (He et al. 2016) for the CIFAR data setup
"""
import torch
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
