"""All code for the residual / HC / mHC comparison (AI301 bonus).

Sources, in this order (see PLAN.md):
  1. mHC paper, arXiv:2512.24880
  2. HC paper, arXiv:2409.19606
  3. ResNet paper (He et al. 2016) for the CIFAR data setup
"""
import time

import lightning.pytorch as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from lightning.pytorch.loggers import WandbLogger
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


def gains_by_depth(matrices):
    """Amax gain of the residual path up to / from every layer, like mHC Fig. 3b and 7b.

    forward_gains[l]  = forward gain of H_l ... H_1   (signal from the first layer up to layer l)
    backward_gains[l] = backward gain of H_L ... H_l  (gradient from the last layer back to layer l)
    """
    forward_gains = []
    backward_gains = []
    for layer in range(len(matrices)):
        # layers 1..l for the forward signal
        forward_gain, _ = amax_gain(chain_product(matrices[:layer + 1]))
        # layers l..L for the backward gradient
        _, backward_gain = amax_gain(chain_product(matrices[layer:]))
        forward_gains.append(forward_gain)
        backward_gains.append(backward_gain)
    return forward_gains, backward_gains


def sinkhorn_errors(matrices):
    """How far the matrices are from doubly stochastic: largest |row sum - 1| and |column sum - 1|."""
    row_error = 0.0
    column_error = 0.0
    for matrix in matrices:
        row_error = max(row_error, (matrix.sum(dim=1) - 1).abs().max().item())
        column_error = max(column_error, (matrix.sum(dim=0) - 1).abs().max().item())
    return row_error, column_error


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


# ---------------------------------------------------------------- training

def learning_rate_factor(step, total_steps):
    """Multiplier for the base learning rate at a given step (mHC Table 5 schedule).

    Linear warmup over the first 2000/30000 = 6.7% of steps, then 1,
    then 0.316 after 80% of training and 0.1 after 90%.
    """
    warmup_steps = max(1, int(total_steps * 2000 / 30000))
    if step < warmup_steps:
        # grow from almost 0 up to 1
        return (step + 1) / warmup_steps
    if step < 0.8 * total_steps:
        return 1.0
    if step < 0.9 * total_steps:
        return 0.316
    return 0.1


class Classifier(pl.LightningModule):
    """Lightning wrapper around Net: loss, accuracy, logging and the optimiser (like lab 2's PetClassifier)."""

    def __init__(self, mode, n_blocks=32, width=64, n_streams=4, lr=8.6e-4, weight_decay=0.1):
        super().__init__()
        # stores the arguments in the checkpoint, so load_from_checkpoint can rebuild the model
        self.save_hyperparameters()
        self.mode = mode
        self.net = Net(mode, n_blocks, width, n_streams)

    def forward(self, images):
        return self.net(images)

    def shared_step(self, batch, stage):
        """Loss and accuracy for one batch; stage is "train", "val" or "test"."""
        images, labels = batch
        logits = self(images)
        loss = F.cross_entropy(logits, labels)
        # share of images whose highest score is the right class
        accuracy = (logits.argmax(dim=1) == labels).float().mean()
        self.log(f"{stage}_loss", loss, on_step=(stage == "train"), on_epoch=True, prog_bar=True)
        self.log(f"{stage}_acc", accuracy, on_epoch=True, prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self.shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self.shared_step(batch, "test")

    def on_before_optimizer_step(self, optimizer):
        """Every 50 steps: gradient norm per block (as in lab 2), and the Amax gain of H_res.

        Sent straight to the logger: self.log would only keep values at Lightning's own
        logging steps, which do not line up with ours.
        """
        if self.global_step % 50 != 0 or self.logger is None:
            return
        metrics = {}

        # gradient flow: average gradient norm over each block's parameters
        for index, block in enumerate(self.net.blocks):
            norms = [p.grad.norm() for p in block.parameters() if p.grad is not None]
            metrics[f"grad_flow/block_{index:02d}"] = torch.stack(norms).mean().item()
        # total gradient norm of the whole network (the paper's Fig. 2b)
        all_norms = [p.grad.norm() for p in self.parameters() if p.grad is not None]
        metrics["grad_norm_total"] = torch.stack(all_norms).norm().item()

        # the plain residual network has no H_res to measure
        if self.mode != "residual":
            matrices = self.net.residual_matrices()
            # gain of the whole residual path through all blocks (mHC Fig. 3b / 7b)
            forward_gain, backward_gain = amax_gain(chain_product(matrices))
            metrics["amax/forward"] = forward_gain
            metrics["amax/backward"] = backward_gain
        if self.mode == "mhc":
            # Sinkhorn check: rows should be exactly 1, columns close to 1
            row_error, column_error = sinkhorn_errors(matrices)
            metrics["sinkhorn/row_error"] = row_error
            metrics["sinkhorn/column_error"] = column_error

        self.logger.log_metrics(metrics, step=self.global_step)

    def configure_optimizers(self):
        """AdamW and the step schedule from mHC Table 5; no weight decay on the H numbers (HC §4)."""
        h_parameters = []
        other_parameters = []
        for name, parameter in self.named_parameters():
            # b_pre, b_post, b_res are the static H numbers
            if name.split(".")[-1] in ("b_pre", "b_post", "b_res"):
                h_parameters.append(parameter)
            else:
                other_parameters.append(parameter)

        optimizer = torch.optim.AdamW(
            [
                {"params": other_parameters, "weight_decay": self.hparams.weight_decay},
                {"params": h_parameters, "weight_decay": 0.0},
            ],
            lr=self.hparams.lr,
            betas=(0.9, 0.95),
            eps=1e-20,
        )
        # total number of optimiser steps in this run, known once the trainer has the data
        total_steps = self.trainer.estimated_stepping_batches
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: learning_rate_factor(step, total_steps)
        )
        # "step": update the learning rate after every batch, not every epoch
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def train_model(mode, n_blocks, epochs, checkpoint_path, group, data_dir="data", num_workers=2, seed=0,
                precision="bf16-mixed"):
    """Train one model, test it once, save the checkpoint. Returns seconds per epoch.

    Logs to W&B project AI301_mHC as run "<group>-<mode>" (group: "trial" or "main").
    precision: "bf16-mixed" as in the paper (L4 / A100), "16-mixed" on a T4; on CPU always 32-bit.
    """
    # same seed for every mode: identical conv weights and identical batch order
    pl.seed_everything(seed)
    train_loader, val_loader, test_loader = make_loaders(data_dir, num_workers=num_workers, seed=seed)
    model = Classifier(mode, n_blocks=n_blocks)

    logger = WandbLogger(project="AI301_mHC", name=f"{group}-{mode}", group=group)
    trainer = pl.Trainer(
        max_epochs=epochs,
        precision=precision if torch.cuda.is_available() else "32-true",  # bf16 as in mHC Eq. 11, if the GPU has it
        logger=logger,
        log_every_n_steps=50,
        enable_checkpointing=False,  # we save the final model ourselves below
    )

    start = time.time()
    trainer.fit(model, train_loader, val_loader)
    seconds_per_epoch = (time.time() - start) / epochs

    # the test set is used exactly once, on the final model
    trainer.test(model, test_loader)
    trainer.save_checkpoint(checkpoint_path)
    # close this W&B run so the next mode starts a new one
    wandb.finish()
    return seconds_per_epoch
