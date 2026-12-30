# TSNorm

**Normalization for Multivariate Time Series Forecasting against Cross-Variable Dependency Shift**

Accepted at the **AAAI 2027 AI4TS Workshop**.

Two traffic sensors may follow the same pattern during rush hour and diverge at midday. TSNorm handles this **cross-variable dependency shift** by applying a Fourier transform across variables at each time step. A forecasting backbone predicts the stable component while a spectral predictor models the changing component. TSNorm combines both forecasts and restores the original scale.

[⚡ Quick start](#quick-start) · [🧩 TSNorm module](norm/TSNorm.py) · [📊 Benchmarks](#benchmarks) · [📖 Citation](#citation)

![TSNorm separates stable and changing components in the frequency domain, forecasts them in parallel, and combines their predictions.](method.png)

## Quick start

Run this CPU example from the repository root. It pairs [TSNorm](norm/TSNorm.py) with [DLinear](model/DLinear.py) and uses synthetic data, so you can check the integration without downloading a dataset or training a model.

```bash
python -m pip install torch numpy einops
```

Each input contains 96 observations of seven variables. The example forecasts the next 24 steps for a batch of two sequences.

```python
from types import SimpleNamespace

import torch
from model import DLinear
from norm import TSNorm

cfg = SimpleNamespace(
    setting="demo", task_name="long_term_forecast", use_norm="TSNorm",
    seq_len=96, pred_len=24, enc_in=7, moving_avg=25,
    window_len=25, n_layers=2, n_hidden=64, n_drop=0.15,
)
norm = TSNorm.Model(cfg).eval()
backbone = DLinear.Model(cfg).eval()

with torch.no_grad():
    x = torch.randn(2, 96, 7)
    stationary, state = norm.normalize(x)
    prediction = backbone(stationary, None, None, None)
    forecast = norm.denormalize(prediction, state)

print(forecast.shape)  # torch.Size([2, 24, 7])
```

The [training loop](exp/exp_long_term_forecasting_norm.py) adds a frequency-domain loss, `norm.loss(prediction, state, target)`, to the mean squared error of the final forecast.

## Benchmarks

The paper evaluates TSNorm on **ETTh1, ETTh2, ETTm1, ETTm2, Electricity, Traffic, and Weather**. The [experiment scripts](scripts/multivariate_forecasting/) contain configurations for DLinear, PatchTST, iTransformer, and SOFTS.

On **Traffic**, TSNorm reduced MSE for all five backbones. DLinear saw the largest drop, from 0.811 to 0.513. These results come from Table 1 of the paper, with a 96-step lookback and a 96-step forecast. Lower values are better.

| Backbone | MSE | MSE with TSNorm | MAE | MAE with TSNorm |
| --- | ---: | ---: | ---: | ---: |
| TimesNet | 0.588 | **0.466** | 0.315 | **0.289** |
| DLinear | 0.811 | **0.513** | 0.516 | **0.374** |
| PatchTST | 0.429 | **0.418** | 0.279 | 0.279 |
| iTransformer | 0.436 | **0.389** | 0.309 | **0.266** |
| SOFTS | 0.386 | **0.383** | 0.261 | **0.254** |

## Citation

```bibtex
@misc{pang2027tsnorm,
  title        = {{TSNorm}: Normalization for Multivariate Time Series Forecasting against Cross-Variable Dependency Shift},
  author       = {Pang, Shuangshuang and Du, Jialong and Liu, Junting and Zhao, Yu and Deng, Pan},
  howpublished = {AI4TS Workshop at AAAI 2027},
  year         = {2027}
}
```
