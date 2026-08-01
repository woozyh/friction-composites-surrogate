#!/usr/bin/python3.12.3


import mlflow
import warnings
from pandas                  import DataFrame
from numpy.typing            import NDArray
from pandas.core.generic     import NDFrame
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import train_test_split
from utils import yml
from src   import (
    data,
    models,
    evaluator,
)


class Run(object):

    """
    Runing entire application, by preparing dataset, dataset and track
    with mlflow(some how silly to import a third party logger but nothing
    to do when the master wants).
    """

    def __init__(self, yamlPath: str, experiments: list[str]) -> None:
        """
        Initializing run class, making objects from data, models, evaluator.

        :param mlRun: mlflow running object.
        :param experiments: list of experimants.
        :return:
        """

        warnings.filterwarnings("ignore")

        try:

            self.dataInfo = yml.readConf(envPath=yamlPath, aspect="DATASET")
            self.modelInfo = yml.readConf(envPath=yamlPath, aspect="MODELS")
            self.sharedParams = yml.readConf(envPath=yamlPath, aspect="SHARED_PARAMS")
            self.modelsManager = models.Models(list(self.modelInfo.keys()))
            
            for experiment in experiments:
                for discretize in [0, 1]:
                    for dName in self.dataInfo:

                        dataset = self.loadDataset(
                            {
                                "dName": dName,
                                "dropColumns": "No.",
                                "discretize": discretize,
                                "inputs": self.dataInfo[dName]["inputs"],
                                "random_state": self.sharedParams["random_state"][0],
                            },
                        )

                        for mName in self.modelInfo:
                            mParams = self.modelInfo[mName]["default-params"]

                            mlflow.set_experiment(experiment)

                            self.trainEval(mName, mParams, dName, dataset, experiment, discretize)

        except Exception as er:
            print(er)

    def loadDataset(self, params: dict[str, any]) -> tuple[NDArray]:
        """
        Loading and dataset based on its name.

        :param params: parameters like name, ...
        :return: dataframe of dataset.
        """

        standard = StandardScaler()
        lenInputs: int = len(params.get("inputs"))
        discretize: int = params.get("discretize")
        
        dataset = data.Preprocess(
            dataset=data.MakeFrame("excel").cnctDataset(data.DataLoader("datasets").datasets),
            params=params,
        ).dataset
        
        dataset = standard.fit_transform(dataset)

        inputs = dataset[:, :lenInputs]
        outputs = dataset[:, lenInputs:]
        
        xTrain, xTest, yTrain, yTest = train_test_split(
            inputs,
            outputs,
            shuffle=True,
            test_size=0.3,
            random_state=42,
        )

        if discretize:
            discretize = data.KBinsDiscretizer(n_bins=8, random_state=42, encode="ordinal", strategy="kmeans")

            xTest = discretize.fit_transform(xTest)
            xTrain = discretize.fit_transform(xTrain)

        runName: str = f"{params.get('dName')}-{'disc' if discretize else 'orig'}"

        mlflow.set_experiment("datasets")

        inCols: list[str] = self.dataInfo[params.get('dName')]["inputs"]
        outCols: list[str] = self.dataInfo[params.get('dName')]["outputs"]

        with mlflow.start_run(run_name=runName):

            DataFrame(xTrain, columns=inCols).to_csv(f"{runName}_xTrain.csv", index=False)
            DataFrame(yTrain, columns=outCols).to_csv(f"{runName}_yTrain.csv", index=False)
            DataFrame(xTest, columns=inCols).to_csv(f"{runName}_xTest.csv", index=False)
            DataFrame(yTest, columns=outCols).to_csv(f"{runName}_yTest.csv", index=False)

            mlflow.log_artifact(f"{runName}_xTrain.csv", artifact_path="data")
            mlflow.log_artifact(f"{runName}_yTrain.csv", artifact_path="data")
            mlflow.log_artifact(f"{runName}_xTest.csv", artifact_path="data")
            mlflow.log_artifact(f"{runName}_yTest.csv", artifact_path="data")

            mlflow.log_input(mlflow.data.from_pandas(DataFrame(xTrain, columns=inCols)),context="xTrain")
            mlflow.log_input(mlflow.data.from_pandas(DataFrame(yTrain, columns=outCols)), context="yTrain")
            mlflow.log_input(mlflow.data.from_pandas(DataFrame(xTest, columns=inCols)), context="xTest")
            mlflow.log_input(mlflow.data.from_pandas(DataFrame(yTest, columns=outCols)), context="yTest")

        return (xTrain, xTest, yTrain, yTest)
    
    def trainEval(self, mName: str, mParams, dName: str, dataset: tuple, experiment: str, discretize: int) -> object:
        """
        Training and evaluating model, storing result with mlflow.

        :param mName: model which training must done withit.
        :param mParams: model parameters.
        :param dName: dataset name.
        :param dataset: dataset [xTrain, xTest, yTrain, yTest].
        :param experiment: experiment [single, multi].
        :param discretize: a binary flag to know discretize applied or not.
        :return:
        """

        xTrain, xTest, yTrain, yTest = dataset

        importantKeys = [
            'testR2', 'testRmse', 'testMae', 'testNrmse',
            'gapR2', 'gapRmse',
            'cvMean', 'cvStd',
            'piMean', 'compositeScore'
        ]

        if experiment == "single":

            for i in range(yTrain.shape[1]):

                self.modelsManager.build(mName, mParams, "single")
                self.modelsManager.train((xTrain, yTrain[:, i]))

                model = self.modelsManager.model
                outColumn: str = self.dataInfo[dName]["outputs"][i]
                
                artifactName: str = f"{mName}-{'discretized' if discretize else 'notDiscretized'}-{dName}-{outColumn}".replace("%", " ").strip()
                
                evals = evaluator.Models(
                    model=model,
                    modelName=artifactName,
                    multiOutput=False,
                    cvFolds=5,
                    randomState=42,
                )
        
                metrics = evals.evaluateAll(
                    dataset=(xTrain, xTest, yTrain[:, i], yTest[:, i]),
                    nBootstrap=50,
                )

                metricsToLog = {k: v for k, v in metrics.items() if k in importantKeys and isinstance(v, (int, float))}
                
                runName: str = f"{mName}-{dName}-{experiment}-{'disc' if discretize else 'orig'}-{outColumn}".replace(" ", "_")
                
                with mlflow.start_run(run_name=runName):            
                    mlflow.log_metrics(metricsToLog)
            
                    mlflow.sklearn.log_model(
                        sk_model=model,
                        name=artifactName,
                        input_example=xTrain[:10],
                        serialization_format="cloudpickle",
                        registered_model_name=artifactName.replace(" ", "_"),
                        signature=mlflow.models.infer_signature(xTrain, model.predict(xTrain)),
                    )

        else:

            self.modelsManager.build(mName, mParams, "multi")
            self.modelsManager.train((xTrain, yTrain))

            model = self.modelsManager.model
            artifactName: str = f"{mName}-{'discretized' if discretize else 'notDiscretized'}-{dName}"

            evals = evaluator.Models(
                model=model,
                modelName=artifactName,
                multiOutput=True,
                cvFolds=5,
                randomState=42,
            )

            metrics = evals.evaluateAll(
                dataset=(xTrain, xTest, yTrain, yTest),
                nBootstrap=50,
            )

            metricsToLog = {k: metrics[k] for k in importantKeys if k in metrics}

            runName: str = f"{mName}-{dName}-{experiment}-{'disc' if discretize else 'orig'}"

            with mlflow.start_run(run_name=runName):
                mlflow.log_metrics(metricsToLog)

                mlflow.sklearn.log_model(
                    params=mParams,
                    sk_model=model,
                    name=artifactName,
                    input_example=xTrain[:10],
                    serialization_format="cloudpickle",
                    registered_model_name=artifactName,
                    signature=mlflow.models.infer_signature(xTrain, model.predict(xTrain)),
                )

        print(artifactName)

if __name__ == "__main__":

    YAML_PATH: str = "environment.yaml"

    mlflowInfo: dict[str, any] = yml.readConf(envPath=YAML_PATH, aspect="MLFLOW")
    experiments: dict[str, str] = mlflowInfo["experiments"]
    
    try:

        mlflow.set_tracking_uri(mlflowInfo["uri"])

        obj = Run(YAML_PATH, experiments)
            
    except Exception as er:
        print(er)
        exit()
