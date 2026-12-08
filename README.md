# Does the order of recent price movements improve cryptocurrency return forecasts?

STAT 363 application-based project. The research question is whether the recent sequence of a coin’s price indicators carries predictive information beyond a strong model that sees their latest values. GABA was the team that placed third in the G-Research competition. This project refits its published LightGBM approach and implements a temporal convolutional network (TCN) that reads eight snapshots of precisely the same 174 columns. It also evaluates a weighted average of the two forecasts.

## Recorded results

Train fits the model, Validation guides model design and parameter choice, and Test scores fixed forecasts. The score is one pooled, asset-weighted Pearson correlation.

| Set | Dates (UTC) | Eligible targets |
| --- | --- | ---: |
| Train | 2018-01-01 to 2019-11-11 | 10,702,928 |
| Validation | 2019-11-11 to 2021-09-21 | 12,783,146 |
| Test | 2021-09-21 to 2022-01-23 | 2,155,395 |

Train and Validation use the historical file. Test uses the later supplement, excluding Bitcoin and Ethereum because the project had already examined those two outcomes in that period.

| Forecast | Validation | Test |
| --- | ---: | ---: |
| GABA refit | 0.03765 | 0.02452 |
| Cross-coin TCN | 0.04726 | 0.02498 |
| 65% cross-coin TCN + 35% GABA | 0.04931 | 0.02824 |

**Order ablation.** Keeping the current observation and all model weights fixed, shuffle only the seven previous observations. Ordered minus shuffled was +0.00169 on Validation and −0.00031 on Test (paired 95% interval [−0.00199, 0.00148]). The validation benefit did not repeat on Test.

**Calibration ablation.** The cross-coin TCN scored 0.04681 before and 0.04726 after calibration on Validation. Calibrating the per-coin TCN raised its score from 0.02568 to 0.02672. Other architecture and training changes were bundled.

The test blend gain over GABA was +0.00372 (paired 95% interval [−0.00111, 0.00859]). The [full Validation summary](reported_results/validation_summary.json) pools eligible rows before calculating correlations. The report’s Test column uses the 12-asset entry of the [frozen forecast evaluation](reported_results/forward_results.json).

## Reproduce

1. Obtain the official files from the [Kaggle data page](https://www.kaggle.com/competitions/g-research-crypto-forecasting/data). Put `train.csv`, `asset_details.csv`, and `supplemental_train.csv` together in a local folder.
2. In a clean checkout, create a Python environment and install `requirements.txt`. The reported run used PyTorch 2.11.0 with CUDA 12.8 on one RTX 5070 Ti. Use the PyTorch build for your hardware. Floating-point differences may change checkpoint or blend selection. A full run trains 98 fold-specific LightGBM models, 56 per-coin neural models, and two cross-coin models, and replays the 56 per-coin fits to measure full-period learning curves.
3. Run `bash run_pipeline.sh /absolute/path/to/kaggle-files`. Use the `PYTHON` environment variable to select your interpreter if needed. Use a fresh checkout for a different dataset or experiment because the training scripts reuse existing fitted weights. Intermediate matrices and per-row predictions stay local.
4. To redraw the published curves without training, run `python project_report/figures.py reported_results local/figures`. The optional `--font` argument accepts a local font file.

## Experimental stages

- [Split and boundary handling](split.py). The historical file is processed in three chronological blocks (50%, 25%, 25%). The first is Train. Together the latter two form Validation. The held-out Test comes from the subsequent official supplement.
- [Benchmark implementation](split_benchmark/). Build the common panel, reproduce GABA’s price-based features and seven-fold refit, train the per-coin TCN, and freeze and score its blend with GABA.
- [Model revision](tcn_followup/). Replay losses, diagnose validation instability and sparse assets, train the cross-coin network, choose the checkpoint and calibration on earlier validation, and select the blend on later validation.
- [Error and forward analyses](project_report/). Check the locked models on later data, quantify large errors using thresholds set on historical validation, and generate the paper’s learning curves.

The original third-place team's [training notebook](https://www.kaggle.com/code/sugghi/training-3rd-place-solution) is the reference for the tree baseline. Its original training dates overlap this project's evaluation dates, so the comparison uses a fresh refit. The sponsor describes the separate live leaderboard in its [competition retrospective](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/).

For reproducibility, archived training scripts retain their historical cache names. In the historical file, cache blocks named `validation` and `test` both belong to Validation in the report. Validation loss curves were recorded during model selection on the first of those two blocks. In the archived aggregate tables, `old_TCN` denotes the per-coin TCN and `new_TCN` denotes the calibrated cross-coin TCN. The equivalent blend keys identify mixtures with the same GABA refit. The three Huber and squared-error panels generated by the plotting command place training on the left axis and validation on the right.
