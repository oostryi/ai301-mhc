# mHC on CIFAR-100: residual vs HC vs mHC

My own implementation of **mHC: Manifold-Constrained Hyper-Connections** (DeepSeek-AI, arXiv:2512.24880) for the AI301 Deep Learning bonus. It is compared with plain residual connections and with the original **Hyper-Connections** (HC, Zhu et al., ICLR 2025, arXiv:2409.19606), using the same CNN and the same data.

**Idea in one line:** HC widens the residual path into n = 4 streams mixed by a learned matrix `H_res`. Across many layers the product of these matrices can blow up or vanish. mHC forces every `H_res` to be doubly stochastic (non-negative, rows and columns sum to 1) with the Sinkhorn–Knopp algorithm, so the product stays stable at any depth.

## Files

| File | What it is |
|---|---|
| `mhc.py` | all the code: data, Sinkhorn–Knopp, Amax gain, HC/mHC connection, network, Lightning module, training |
| `train.ipynb` | Colab GPU: data look, adversarial validation, trial run, the 3 real runs (checkpoints to Drive, metrics to W&B) |
| `results.ipynb` | Colab CPU: loads checkpoints and W&B history, then plots and the results table |
| `DECISIONS.md` | every component: what / why / result, and which paper it comes from |
| `PLAN.md` | the plan, and why each choice was made |

## How to run

1. Open [`train.ipynb` in Colab](https://colab.research.google.com/github/your-github-username/ai301-mhc/blob/main/train.ipynb) with an L4 GPU. Mount Drive from the sidebar and add the `WANDB_API_KEY` secret. Run the trial, then the real runs.
2. Open [`results.ipynb` in Colab](https://colab.research.google.com/github/your-github-username/ai301-mhc/blob/main/results.ipynb). It needs no GPU.

## Results

Pending.
