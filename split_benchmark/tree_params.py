SEED = 8586
TREE_PARAMS = dict(objective="regression", metric="rmse", max_depth=5, max_bin=600,
                   min_data_in_leaf=50, learning_rate=0.03, bagging_fraction=0.7,
                   bagging_freq=1, feature_fraction=1.0, lambda_l1=0.5, lambda_l2=2.0,
                   extra_trees=True, zero_as_missing=True, verbosity=-1, seed=SEED,
                   feature_fraction_seed=SEED, bagging_seed=SEED, extra_seed=SEED,
                   data_random_seed=SEED, num_threads=4, force_col_wise=True)
