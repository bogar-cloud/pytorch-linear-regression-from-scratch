# Linear Regression from Scratch with PyTorch

A learning project exploring autograd, manual gradient descent, SGD, and learning-rate tuning on synthetic delivery-price data.

## Problem

Fit `y = 3x + 5` for inputs 1 through 10, starting with weight 1 and bias 0. Use mean squared error and 1,000 full-batch updates.

## Debugging experiment

During the original exercise, manual parameter updates were accidentally left in the SGD loop. Both updates used the same gradients, effectively doubling the learning rate from 0.012 to 0.024. Removing the manual update and setting SGD to 0.024 reproduced nearly the same result.

| Original experiment | Final MSE (reported) |
|---|---:|
| Manual, 0.012 | ~0.0002 |
| Double update, 0.012 + 0.012 | 7.5055e-9 |
| Correct SGD, 0.024 | 7.2150e-9 |

The notebook reconstructs these experiments and includes an SGD baseline at 0.012. Exact floating-point results can vary. The bug is reproduced only for comparison, not as recommended training code. A higher learning rate is not universally better; these results are specific to this synthetic dataset and training budget. No real-world generalization is claimed.

![Training loss curves](assets/loss_curves.png)

## Run locally

```bash
pip install -r requirements.txt
jupyter notebook linear_regression.ipynb
```

Run all cells in order. CPU is sufficient. The notebook generates and saves the training curves as `loss_curves.png`.

## Learning outcomes

- Forward pass, MSE and backpropagation
- Manual parameter updates with `torch.no_grad()`
- SGD and gradient clearing
- Controlled comparisons and debugging

This repository is a cleaned-up reconstruction of a guided learning exercise.
