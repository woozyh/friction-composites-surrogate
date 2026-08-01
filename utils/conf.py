YAML_CONF: dict[str, dict] = {
    "PATH": {},
    "EDA": {
        "LOF": {"n_neighbors": 8},
        "ISOF": {"random_state": 42}
    },
    "MLFLOW": {
        "experiments": {
            "multi": "multiOutputRegression",
            "single": "singleOutputRegression",
        },
        "uri": "http://127.0.0.1:1234",
        "fallback": "sqlite:///mlflow.db",
    },
    "DATASET": {
        "0136": {
            "inputs": ['Tool Shape', 'Rotational Speed', 'Plunging Speed', 'Composite Volume Fraction (%)'],
            "outputs": ['Si Particle Size (um)', 'Hardness (HV)', 'wear rate','Ultimate Compression Strength (MPa)','Elongation (%)','Temperature (°C)','Strain'],

        },
        "0172": {
            "inputs": ['Tool Shape', 'Rotational Speed', 'Plunging Speed', 'Composite Volume Fraction (%)'],
            "outputs": ['Si Particle Size (um)', 'Hardness (HV)', 'wear rate', 'Ultimate Compression Strength (MPa)', 'Elongation (%)'],
        },
        "3772": {
            "inputs": ['Tool Shape', 'Rotational Speed', 'Plunging Speed', 'Composite Volume Fraction (%)'],
            "outputs": ['Si Particle Size (um)', 'Hardness (HV)', 'wear rate', 'Ultimate Compression Strength (MPa)', 'Elongation (%)'],
        },
    },
    "SHARED_PARAMS": {
        "random_state": [42, 5],
        "n_jobs": -1,
    },
    "MODELS": {
        "LinearRegression": {
            "default-params": {
                "fit_intercept": True
            }
        },
        "Ridge": {
            "default-params": {
                "alpha": 1.0,
                "fit_intercept": True,
                "solver": "auto",
                "max_iter": None,
                "tol": 0.001,
                "random_state": 42
            }
        },
        "ElasticNet": {
            "default-params": {
                "alpha": 0.5,
                "l1_ratio": 0.5,
                "fit_intercept": True,
                "max_iter": 1000,
                "tol": 0.0001,
                "warm_start": False,
                "positive": False,
                "selection": "cyclic"
            }
        },
        "SVR": {
            "default-params": {
                "kernel": "rbf",
                "degree": 3,
                "gamma": "scale",
                "coef0": 0.0,
                "tol": 0.001,
                "C": 1.0,
                "epsilon": 0.1,
                "shrinking": True,
                "cache_size": 200,
                "verbose": False,
                "max_iter": -1
            }
        },
        "GaussianProcessRegressor": {
            "default-params": {
                "alpha": 1e-06,
                "optimizer": "fmin_l_bfgs_b",
                "n_restarts_optimizer": 5,
                "normalize_y": True,
                "copy_X_train": True
            }
        },
        "RandomForestRegressor": {
            "default-params": {
                "n_estimators": 100,
                "criterion": "squared_error",
                "max_depth": 5,
                "min_samples_split": 5,
                "min_samples_leaf": 3,
                "min_weight_fraction_leaf": 0.0,
                "max_features": "sqrt",
                "max_leaf_nodes": None,
                "min_impurity_decrease": 0.0,
                "bootstrap": True,
                "oob_score": False,
                "n_jobs": -1,
                "verbose": 0,
                "warm_start": False
            }
        },
        "ExtraTreesRegressor": {
            "default-params": {
                "n_estimators": 100,
                "criterion": "squared_error",
                "max_depth": 5,
                "min_samples_split": 5,
                "min_samples_leaf": 3,
                "min_weight_fraction_leaf": 0.0,
                "max_features": "sqrt",
                "max_leaf_nodes": None,
                "min_impurity_decrease": 0.0,
                "bootstrap": False,
                "oob_score": False,
                "n_jobs": -1,
                "verbose": 0,
                "warm_start": False
            }
        },
        "GradientBoostingRegressor": {
            "default-params": {
                "loss": "squared_error",
                "learning_rate": 0.05,
                "n_estimators": 80,
                "subsample": 0.8,
                "criterion": "friedman_mse",
                "min_samples_split": 5,
                "min_samples_leaf": 3,
                "min_weight_fraction_leaf": 0.0,
                "max_depth": 3,
                "min_impurity_decrease": 0.0,
                "init": None,
                "max_features": None,
                "alpha": 0.9,
                "verbose": 0,
                "max_leaf_nodes": None,
                "warm_start": False,
                "validation_fraction": 0.1,
                "n_iter_no_change": None,
                "tol": 0.0001,
                "random_state": 42
            }
        },
        "XGBRegressor": {
            "default-params": {
                "n_estimators": 80,
                "max_depth": 3,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "colsample_bylevel": 1.0,
                "colsample_bynode": 1.0,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "gamma": 0.0,
                "min_child_weight": 3,
                "max_delta_step": 0,
                "objective": "reg:squarederror",
                "booster": "gbtree",
                "tree_method": "auto",
                "n_jobs": -1,
                "random_state": 42,
                "verbosity": 0,
                "early_stopping_rounds": None,
                "importance_type": "gain"
            }
        },
        "MLPRegressor": {
            "default-params": {
                "hidden_layer_sizes": [32, 8],
                "activation": "relu",
                "solver": "adam",
                "alpha": 0.01,
                "batch_size": "auto",
                "learning_rate": "constant",
                "learning_rate_init": 0.001,
                "power_t": 0.5,
                "max_iter": 1500,
                "shuffle": True,
                "random_state": 42,
                "tol": 0.0001,
                "verbose": False,
                "warm_start": False,
                "momentum": 0.9,
                "nesterovs_momentum": True,
                "early_stopping": True,
                "validation_fraction": 0.15,
                "beta_1": 0.9,
                "beta_2": 0.999,
                "epsilon": 1e-08,
                "n_iter_no_change": 15
            },
        },
    },
}
