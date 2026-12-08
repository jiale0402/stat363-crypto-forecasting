# Does the order of recent price movements improve cryptocurrency return forecasts?

STAT 363 application-based project. The research question is whether the recent sequence of a coin’s price indicators carries predictive information beyond a strong model that sees their latest values. GABA was the team that placed third in the G-Research competition. This project refits its published LightGBM approach and implements a temporal convolutional network (TCN) that reads eight snapshots of precisely the same 174 columns. It also evaluates a weighted average of the two forecasts.

## Recorded results

The score is one pooled, asset-weighted Pearson correlation. The first test period informed the model revision. The final test uses the later official supplement, with Bitcoin and Ethereum omitted from the primary comparison because their later outcomes had already been explored in earlier work.

| Evaluation | GABA refit | Shared TCN | 65% TCN + 35% GABA |
| --- | ---: | ---: | ---: |
| Historical holdout, 14 assets | 0.02815 | 0.03555 | 0.03703 |
| Later forward period, 14 assets | 0.02416 | 0.02533 | 0.02833 |
| Reserved forward asset-periods, 12 assets | 0.02452 | 0.02498 | 0.02824 |

The reserved-sample blend gain was 0.00372. Its paired seven-day block bootstrap 95% interval was [−0.00111, 0.00859]. The full estimates, learning curves, and error diagnostics are in [reported_results](reported_results/).

## Reproduce

1. Obtain the official files from the [Kaggle data page](https://www.kaggle.com/competitions/g-research-crypto-forecasting/data). Put `train.csv`, `asset_details.csv`, and `supplemental_train.csv` together in a local folder.
2. In a clean checkout, create a Python environment and install `requirements.txt`. The reported run used PyTorch 2.11.0 with CUDA 12.8 on one RTX 5070 Ti. Use the PyTorch build for your hardware. Floating-point differences may change checkpoint or blend selection. A full run trains 98 fold-specific LightGBM models, 56 asset-specific neural models, and two shared models, and replays the 56 original fits to measure full-period learning curves.
3. Run `bash run_pipeline.sh /absolute/path/to/kaggle-files`. Use the `PYTHON` environment variable to select your interpreter if needed. Use a fresh checkout for a different dataset or experiment because the training scripts reuse existing fitted weights. Intermediate matrices and per-row predictions stay local.
4. To redraw the published curves without training, run `python project_report/figures.py reported_results local/figures`. The optional `--font` argument accepts a local font file.

## Experimental stages

- [Split and boundary handling](split.py). Divide observed minute timestamps 50/25/25 and purge training and validation targets whose 16-minute endpoint crosses the next boundary.
- [Benchmark implementation](split_benchmark/). Build the common panel, reproduce GABA’s price-based features and seven-fold refit, train the original TCN, and freeze and score the original blend.
- [Model revision](tcn_followup/). Replay losses, diagnose validation instability and sparse assets, train the shared network, choose the checkpoint and calibration on earlier validation, and select the blend on later validation.
- [Error and forward analyses](project_report/). Check the locked models on later data, quantify large errors using thresholds set on historical validation, and generate the paper’s learning curves.

The original third-place team's [training notebook](https://www.kaggle.com/code/sugghi/training-3rd-place-solution) is the reference for the tree baseline. Its original training dates overlap this project's local holdout, so the comparison uses a fresh refit. The sponsor describes the separate live leaderboard in its [competition retrospective](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/).
