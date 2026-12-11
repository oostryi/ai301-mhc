"""All code for the residual / HC / mHC comparison (AI301 bonus).

Sources, in this order (see PLAN.md):
  1. mHC paper, arXiv:2512.24880
  2. HC paper, arXiv:2409.19606
  3. ResNet paper (He et al. 2016) for the CIFAR data setup
"""
import torch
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
