# mHC on CIFAR-100: residual vs HC vs mHC

My own implementation of **mHC: Manifold-Constrained Hyper-Connections** (DeepSeek-AI, arXiv:2512.24880) for the AI301 Deep Learning bonus. It is compared with plain residual connections and with the original **Hyper-Connections** (HC, Zhu et al., ICLR 2025, arXiv:2409.19606), using the same CNN and the same data.

**Idea in one line:** HC widens the residual path into n = 4 streams mixed by a learned matrix `H_res`. Across many layers the product of these matrices can blow up or vanish. mHC forces every `H_res` to be doubly stochastic (non-negative, rows and columns sum to 1) with the Sinkhorn–Knopp algorithm, so the product stays stable at any depth.

## Files

| File | What it is |
|---|---|
| `mhc.py` | all the code: data, Sinkhorn–Knopp, Amax gain, HC/mHC connection, network, Lightning module, training |
| `train.ipynb` | Colab GPU: data look, adversarial validation, trial run, the 3 real runs (checkpoints to Drive, metrics to W&B) |
| `results.ipynb` | Colab CPU: loads checkpoints and W&B history, then plots and the results table |

## How to run

1. Open [`train.ipynb` in Colab](https://colab.research.google.com/github/oostryi/ai301-mhc/blob/main/train.ipynb) with an L4 GPU. Mount Drive from the sidebar and add the `WANDB_API_KEY` secret. Run the trial, then the real runs.
2. Open [`results.ipynb` in Colab](https://colab.research.google.com/github/oostryi/ai301-mhc/blob/main/results.ipynb). It needs no GPU.

## Results

32 blocks, 30 epochs, one seed (0) per mode, L4 GPU with bf16. All numbers and plots are in `results.ipynb`; the training curves are in W&B: [osstryi-kyiv-school-of-economics/AI301_mHC](https://forge.coreweave.com/wandb/osstryi-kyiv-school-of-economics/AI301_mHC) (group `main`).

| Mode | Val acc | Test acc | Parameters | Final gain, forward | Final gain, backward |
|---|---|---|---|---|---|
| residual | 60.76% | 62.44% | 2,375,844 | — | — |
| HC | 63.80% | 64.02% | 2,376,612 | 1.01 | 0.25 |
| mHC | 61.34% | 62.45% | 2,376,612 | 1.00 | 1.03 |

"Final gain" is the Amax gain of the product of all 32 `H_res` after training (1 = the residual path neither grows nor shrinks the signal).

- **Stability (the paper's main claim): confirmed.** HC's gain drifts during training: forward it drops to about 0.3, rises to about 5–6 around step 2,500 and only comes back to about 1 at the end; backward it falls to about 0.25 and stays there. mHC stays at 1 for the whole run. Sinkhorn check: mHC rows sum to 1 (error 1e-7), columns to within 0.007.
- **Gradients:** the total gradient norm is about the same for all three. By block, residual and mHC fall smoothly with depth; HC's rises again in the last 16 blocks.
- **Accuracy: HC is best here, mHC equals the residual net.** HC is 1.6 pp ahead on the test set, above the ~1 pp we treat as noise, but this is one seed. The paper's accuracy gain over HC comes from 27B models, where HC's drift causes loss spikes; in our 2.4M-parameter CNN the drift did not hurt accuracy, and mHC's constraint did not help it.
