#!/usr/bin/python3.12.3


from pickle                   import dump
from typing                   import Callable
from xgboost                  import XGBRegressor
from sklearn.svm              import SVR
from sklearn.multioutput      import MultiOutputRegressor
from sklearn.neural_network   import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.ensemble         import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model     import (
    Ridge,
    ElasticNet,
    LinearRegression,
)


class Models(object):

    """
    Managing models by buidling, training, tuning, logging with mlflow.
    """

    MODELS: dict[str, Callable] = {
        "SVR": SVR,
        "Ridge": Ridge,
        "ElasticNet": ElasticNet,
        "XGBRegressor": XGBRegressor,
        "MLPRegressor": MLPRegressor,
        "LinearRegression": LinearRegression,
        "ExtraTreesRegressor": ExtraTreesRegressor,
        "RandomForestRegressor": RandomForestRegressor,
        "GaussianProcessRegressor": GaussianProcessRegressor,
        "GradientBoostingRegressor": GradientBoostingRegressor,
    }
    
    def __init__(self, mNames: list[str]) -> None:
        """
        Initializing Models class.

        :param mNames: model names.
        :return:
        """

        try:
            missing = []
            
            for model in mNames:
                if model not in self.MODELS:
                    missing.append(model)

            if len(missing) > 0:
                raise Exception(f"{missing} models are missing.")

        except Exception as er:
            print(er)

    def build(self, mName: str, params: dict, experiment: str) -> None:
        """
        Building Model with params.

        :param mName: model name from self.MODELS.
        :param params: model parameters to build the model.
        :param experiment: single or multioutput.
        :return:
        """

        try:
            if experiment == "single":
                self.model = self.MODELS[mName](**params)
            else:
                self.model = MultiOutputRegressor(self.MODELS[mName](**params), n_jobs=-1)

        except Exception as er:
            print(f"During building {mName}: \n{er}")

    def train(self, dataset: tuple) -> None:
        """
        Training the model with dataset.

        :param dataset: dataset containing train samples.
        :return:
        """

        xTrain, yTrain = dataset
        
        try:
            self.model.fit(xTrain, yTrain)
            
        except Exception as er:
            print(er)

    def evaluate(self, evals: dict[str, Callable], dataset: tuple) -> dict:
        """
        Evaluating models with eavluation metrics.

        :param evals: evaluation metrics.
        :return:
        """

        xTest, yTest = dataset

        for _eval in evals:
            pass


    def save(self, _path: str, mName: str) -> None:
        """
        Saving models.

        :param _path: saving models under specified path.
        :param mName: unique model name.
        :return:
        """

        try:
            if path.exists(_path):
                with open(f"{_path}/{mName}", "b") as mfile:
                    dump(self.model, mfile)
            else:
                raise Exception(f"There is no such path exists. {_path}")

        except Exception as er:
            print(er)

