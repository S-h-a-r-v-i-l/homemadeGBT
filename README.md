# homemadeGBT

A gradient boosted tree regressor written from scratch in Python, using NumPy for the math and Numba (`@njit`) to compile the hot loops.

It follows the second-order boosting recipe from XGBoost (Chen & Guestrin, 2016), but builds **oblivious (symmetric) trees** over **histogram-binned features** and trains on a **log-cosh loss**, a smooth, outlier-robust alternative to squared error. No scikit-learn, XGBoost or LightGBM code is used; every step from binning to split search to leaf weights is implemented here.

> A C++ rewrite of this design is in progress in [GBDT](https://github.com/S-h-a-r-v-i-l/GBDT).

## Highlights

- **Second-order boosting.** Each round uses both the gradient $g_i$ and Hessian $h_i$ of the loss at every row, not just residuals.
- **Log-cosh loss.** $L(r) = \log\cosh(r)$ with $r = \hat{y} - y$, so $g = \tanh(r)$ and $h = 1 - \tanh^2(r)$. It behaves like squared error near zero and like absolute error for large residuals.
- **Oblivious trees.** Every node at a given depth uses the same (feature, threshold) split, so a depth-$d$ tree has exactly $2^d$ leaves and a prediction is just $d$ comparisons.
- **Histogram split search.** Features are bucketed into quantile bins once, up front. Split search then sums $g$ and $h$ per bin and scans bin boundaries instead of sorting raw values every round.
- **Regularized gain and leaf weights.** L2 penalty $\lambda$ on leaf weights and a minimum-gain threshold $\gamma$ per split.
- **Target scaling.** Targets are divided by their standard deviation before training and predictions are rescaled after, so the same hyperparameters work whether targets are in dollars or in basis points.
- **Staged predictions.** `predict` returns the running prediction after every tree, which makes it easy to see how error falls as trees are added.
- **Tested.** 21 pytest tests cover binning, histograms, node assignment, tree fitting, the full boosting loop and inference, including checks against independently built reference implementations.

## How it works

**1. Binning** (`gbt/data/binning.py`). Each feature is split into `bin_count` quantile bins using percentiles, and every value is replaced by its bin index. This happens once before training.

**2. Gradients and Hessians** (`gbt/loss/logcosh.py`). The model starts from the mean target. At each round, the log-cosh gradient and Hessian are computed for every row against the current predictions.

**3. Histograms** (`gbt/tree/histogram.py`). For a candidate feature, rows are grouped by (current node, bin), and $g$ and $h$ are summed into a `[num_nodes, bin_count, 2]` histogram.

**4. Split search** (`gbt/tree/splitter.py`). For each bin boundary, cumulative sums give the left and right totals $(G_L, H_L)$ and $(G_R, H_R)$ in every node. Because the tree is oblivious, the gain of a boundary is summed across all nodes at that depth:

$$
\text{Gain} = \sum_{\text{nodes}} \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma
$$

The (feature, bin) with the highest positive gain becomes the split for that whole level. If no split has positive gain, the tree stops growing early.

**5. Leaf weights** (`gbt/tree/oblivious_tree.py`). Each row's node index doubles at every level (`2n` for left, `2n + 1` for right), so after the last split it points straight at a leaf. Leaf values are the Newton step

$$
w = -\frac{G}{H + \lambda}
$$

**6. Boosting loop** (`gbt/ensemble/booster.py`). Each new tree's leaf values are shrunk by the learning rate $\eta$ and added to the predictions, then gradients are recomputed and the next tree is fit:

$$
\hat{y}^{(t)} = \hat{y}^{(t-1)} + \eta \, f_t(x)
$$

**7. Inference** (`gbt/ensemble/predictor.py`). New data is binned with the training bin edges, routed through each tree's splits, and the scaled leaf values are summed onto the base prediction.

## Getting started

Requirements: Python 3, NumPy, Numba, and pytest for the tests.

```bash
git clone https://github.com/S-h-a-r-v-i-l/homemadeGBT.git
cd homemadeGBT
pip install numpy numba pytest
```

Run the example, which fits a 150-tree model to a small synthetic house-price dataset (age, square footage, interest rate) and prints sample predictions, RMSE, MAE and how RMSE falls as trees are added:

```bash
PYTHONPATH=. python examples/train_example.py
```

Run the tests from the repository root:

```bash
python -m pytest
```

## Usage

```python
import numpy as np
from gbt.ensemble.booster import fit_ensemble
from gbt.ensemble.predictor import predict

# features: shape (num_features, num_rows), one row per feature
features = np.array([feature_a, feature_b, feature_c])

trees, bin_edges, base_prediction = fit_ensemble(features, targets, m=150)
final_pred, staged_preds = predict(features, trees, bin_edges, base_prediction)
```

Hyperparameters live in `gbt/config.py`:

| Name | Default | Meaning |
| --- | --- | --- |
| `max_depth` | `2` | Depth of each oblivious tree ($2^d$ leaves) |
| `learning_rate` | `0.1` | Shrinkage $\eta$ applied to each tree |
| `bin_count` | `10` | Quantile bins per feature |
| `lambda_` | `1.0` | L2 regularization on leaf weights |
| `gamma` | `0.1` | Minimum gain required to make a split |

The number of trees is passed to `fit_ensemble` as `m`.

## Project structure

```
gbt/
├── config.py              # hyperparameters
├── data/binning.py        # quantile bin edges and bin assignment
├── loss/logcosh.py        # log-cosh loss, gradient and Hessian
├── tree/histogram.py      # per-node gradient/Hessian histograms, node routing
├── tree/splitter.py       # level-wise split gain search
├── tree/oblivious_tree.py # fits one oblivious tree and its leaf weights
├── ensemble/booster.py    # boosting loop and target scaling
├── ensemble/predictor.py  # inference and staged predictions
└── utils/metrics.py       # RMSE, MAE, log-cosh
examples/train_example.py  # end-to-end demo on synthetic data
tests/                     # pytest suite
```

## References

- J. H. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine," *Annals of Statistics*, 2001.
- T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *KDD*, 2016.
- L. Prokhorenkova et al., "CatBoost: unbiased boosting with categorical features," *NeurIPS*, 2018 (oblivious trees).
