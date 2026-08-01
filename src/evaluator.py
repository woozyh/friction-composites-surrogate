#!/usr/bin/python3.12.3

import numpy as array
from pandas                import DataFrame
from numpy.typing          import NDArray
from sklearn.base          import clone
from sklearn.ensemble      import IsolationForest
from sklearn.neighbors     import LocalOutlierFactor
from pandas.core.generic   import NDFrame
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing                import (
    Any,
    Dict,
    Tuple,
    Optional,
)
from scipy.stats           import (
    kstest,
    shapiro,
    pearsonr,
    anderson,
    spearmanr,
    kendalltau,
)
from sklearn.metrics       import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)
from sklearn.model_selection import (
    KFold,
    cross_val_score,
)

class StatEDA(object):

    """
    Applying Exploratory Data Analysis from statistics paradigm.
    """
    
    def __init__(self, dataset: NDFrame, params: dict[str, int | str | list | float]=None) -> None:
        """
        EDA Initializer, setting meta params to makin dataset,
        more applicable by removing unnecessery columns, such
        like columns with 0 variaition.

        :param dataset: dataset which analysis will apply.
        :param params: parameters to modify dataset.
        :return:
        """
        
        try:
        
            if isinstance(dataset, NDFrame):
                self.dataset = dataset.drop(columns=params.get("dropColumns")).loc[dataset["name"] == params.get("dName")].drop(columns="name").dropna(axis=1)
#                self.dataset = self.dataset[:, self.dataset.select_dtypes(include="number").columns]
                self.inputs  = self.dataset.columns[:4]
                self.outputs = self.dataset.columns[4:]

            else:
                raise Exception("Error: The dataset which passed is not a pandas dataframe.")
            
        except Exception as er:
            print(er)
            exit()

        
    def std(self, ) -> NDFrame:
        """
        Calculating standard deviation for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return self.dataset.std()
        
    def mode(self, ) -> NDFrame:
        """
        Finding mode for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return self.dataset.mode()

    def mean(self, ) -> NDFrame:
        """
        Calculating mean for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return self.dataset.mean()

    def median(self, ) -> NDFrame:
        """
        Calculating median for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return self.dataset.median()

    def kurtosis(self, ) -> NDFrame:
        """
        Calculating kurtosis for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return self.dataset.kurt()

    def variance(self, ) -> NDFrame:
        """
        Calculating variance for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return self.dataset.var()

    def skewness(self, ) -> NDFrame:
        """
        Calculating skewness for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return self.dataset.skew()

    def shapiroWilk(self, ) -> NDFrame:
        """
        Calculating shapiro wilk for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return DataFrame({column: {"statistic": shapiro(self.dataset[column]).statistic, "pvalue": shapiro(self.dataset[column]).pvalue} for column in self.dataset.columns})
    
    def andersonDarling(self,) -> NDFrame:
        """
        Calculating anderson darling for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return DataFrame({column: {"statistic": anderson(self.dataset[column]).statistic, "loc": anderson(self.dataset[column]).fit_result.params.loc, "scale": anderson(self.dataset[column]).fit_result.params.scale, "message": anderson(self.dataset[column]).fit_result.success} for column in self.dataset.columns})

    def kolmogorovSmirnov(self,) -> NDFrame:
        """
        Calculating kolmogorov smirov for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return DataFrame({column: {"statistic": kstest(self.dataset[column], "norm").statistic, "pvalue": kstest(self.dataset[column], "norm").pvalue, "location": kstest(self.dataset[column], "norm").statistic_location, "sign": kstest(self.dataset[column], "norm").statistic_sign} for column in self.dataset.columns})


    def kendall(self,) -> NDFrame:
        """
        Calculating kendall score between input and output.

        :param:
        :return: dataframe consisting the result.
        """

        x = PCA(1).fit_transform(StandardScaler().fit_transform(self.dataset[self.inputs]))
        y = PCA(1).fit_transform(StandardScaler().fit_transform(self.dataset[self.outputs]))

        r = kendalltau(x, y)

        return DataFrame({"kendall": {"statistic": r.statistic,"pvalue": r.pvalue}})

    def pearson(self,) -> NDFrame:
        """
        Calculating pearson score between input and output.

        :param:
        :return: dataframe consisting the result.
        """

        x = PCA(1).fit_transform(StandardScaler().fit_transform(self.dataset[self.inputs]))
        y = PCA(1).fit_transform(StandardScaler().fit_transform(self.dataset[self.outputs]))

        r = pearsonr(x, y)

        return DataFrame({"pearson": {"statistic": r.statistic,"pvalue": r.pvalue}})

    def spearman(self,) -> NDFrame:
        """
        Calculating spearman score between input and output.

        :param:
        :return: dataframe consisting the result.
        """

        x = PCA(1).fit_transform(StandardScaler().fit_transform(self.dataset[self.inputs]))
        y = PCA(1).fit_transform(StandardScaler().fit_transform(self.dataset[self.outputs]))

        r = spearmanr(x, y)

        return DataFrame({"spearman": {"statistic": r.statistic,"pvalue": r.pvalue}})

    def LOF(self, noNeighbors: int = 8) -> NDFrame:
        """
        Calculating standard deviation for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """
        
        lof = LocalOutlierFactor(n_neighbors=noNeighbors)

        return DataFrame({column: {"outliers": (lof.fit_predict(array(self.dataset[column]).reshape(-1, 1)) == -1).sum(), "inliers": (lof.fit_predict(array(self.dataset[column]).reshape(-1, 1)) == 1).sum(), "noNeighbors": noNeighbors} for column in self.dataset.columns})

    def IQR(self, ) -> NDFrame:
        """
        Calculating standard deviation for each column in dataset.

        :param:
        :return: dataframe consisting the result.
        """

        return self.dataset.quantile()

    def isolationForest(self,) -> NDFrame:
        """
        Calculating isolation forest for each column in dataset.

        :param:
        :return: dataframe consisting result.
        """

        isof = IsolationForest(random_state=42)

        return DataFrame({column: {"outliers": (isof.fit_predict(array(self.dataset[column]).reshape(-1, 1)) == -1).sum(), "inliers": (isof.fit_predict(array(self.dataset[column]).reshape(-1, 1)) == 1).sum()} for column in self.dataset.columns})

    def stat(self, sName: str) -> NDFrame:
        """
        Getting the result of each statistic index like a dealer.

        :param sName: statistical function name.
        :return: dataframe consisting the result.
        """

        match sName:

            case "std":
                return self.std()

            case "mean":
                return self.mean()

            case "mode":
                return self.mode()

            case "median":
                return self.median()

            case "variance":
                return self.variance()

            case "kurtosis":
                return self.kurtosis()

            case "skewness":
                return self.skewness()

            case "shapiro":
                return self.shapiroWilk()

            case "anderson":
                return self.andersonDarling()

            case "kolmogorov":
                return self.kolmogorovSmirnov()

            case "kendall":
                return self.kendall()

            case "spearman":
                return self.spearman()

            case "pearson":
                return self.pearson()
                            
            case "lof":
                return self.LOF(noNeighbors=9)

            case "isof":
                return self.isolationForest()

            case "iqr":
                return self.IQR()


class Models(object):
    """
    Evaluating models based on specified metrics.
    """

    def __init__(
        self,
        model: object,
        modelName: str,
        multiOutput: bool = False,
        cvFolds: int = 5,
        randomState: int = 42
    ) -> None:
        """
        Initializing Models class.

        :param model: complete trained model object.
        :param modelName: model name.
        :param multiOutput: whether model is multi-output.
        :param cvFolds: number of cross-validation folds.
        :param randomState: random state for reproducibility.
        :return:
        """
        self.model = model
        self.modelName = modelName
        self.multiOutput = multiOutput
        self.cvFolds = cvFolds
        self.randomState = randomState
        self.results = {}
        self.XTrain = None
        self.yTrain = None

    def rootMeanSquaredError(self, yTrue: NDArray, yPred: NDArray) -> float:
        """
        Calculating root mean squared error.

        :param yTrue: true values.
        :param yPred: predicted values.
        :return:
        """
        return array.sqrt(mean_squared_error(yTrue, yPred))

    def normalizedRmse(self, yTrue: NDArray, yPred: NDArray) -> float:
        """
        Calculating normalized RMSE.

        :param yTrue: true values.
        :param yPred: predicted values.
        :return:
        """
        rmse = self.rootMeanSquaredError(yTrue, yPred)
        rangeVal = yTrue.max() - yTrue.min()
        return rmse / rangeVal if rangeVal != 0 else array.nan

    def getMultioutputMode(self, y: NDArray) -> str:
        """
        Determining multioutput mode based on data.

        :param y: target values.
        :return:
        """
        if self.multiOutput or (y.ndim > 1 and y.shape[1] > 1):
            return 'uniform_average'
        return 'uniform_average'

    def evaluateAll(
        self,
        dataset: Tuple[NDArray, NDArray, NDArray, NDArray],
        nBootstrap: int = 100
    ) -> Dict[str, float]:
        """
        Running all evaluations and returning flat numeric results dictionary.

        :param dataset: (XTrain, XTest, yTrain, yTest)
        :param nBootstrap: number of bootstrap iterations.
        :return:
        """
        XTrain, XTest, yTrain, yTest = dataset
        self.XTrain = XTrain
        self.yTrain = yTrain

        yPredTrain = self.model.predict(XTrain)
        yPredTest = self.model.predict(XTest)

        multioutput = self.getMultioutputMode(yTest)

        trainR2 = r2_score(yTrain, yPredTrain, multioutput=multioutput)
        testR2 = r2_score(yTest, yPredTest, multioutput=multioutput)
        trainRmse = self.rootMeanSquaredError(yTrain, yPredTrain)
        testRmse = self.rootMeanSquaredError(yTest, yPredTest)

        results = {
            'trainR2': trainR2,
            'testR2': testR2,
            'trainRmse': trainRmse,
            'testRmse': testRmse,
            'testMae': mean_absolute_error(yTest, yPredTest, multioutput=multioutput),
            'testNrmse': self.normalizedRmse(yTest, yPredTest),
            'gapR2': trainR2 - testR2,
            'gapRmse': testRmse - trainRmse,
        }

        if self.multiOutput or (yTest.ndim > 1 and yTest.shape[1] > 1):
            r2PerTarget = r2_score(yTest, yPredTest, multioutput='raw_values')
            rmsePerTarget = array.sqrt(mean_squared_error(yTest, yPredTest, multioutput='raw_values'))
            maePerTarget = mean_absolute_error(yTest, yPredTest, multioutput='raw_values')

            for i in range(yTest.shape[1]):
                results[f'target{i}R2'] = r2PerTarget[i]
                results[f'target{i}Rmse'] = rmsePerTarget[i]
                results[f'target{i}Mae'] = maePerTarget[i]

        kf = KFold(n_splits=self.cvFolds, shuffle=True, random_state=self.randomState)

        if self.multiOutput or (yTrain.ndim > 1 and yTrain.shape[1] > 1):
            from sklearn.multioutput import MultiOutputRegressor
            if not hasattr(self.model, 'estimators_'):
                cvModel = MultiOutputRegressor(self.model)
            else:
                cvModel = self.model
            cvScores = cross_val_score(cvModel, XTrain, yTrain, cv=kf, scoring='r2')
        else:
            cvScores = cross_val_score(self.model, XTrain, yTrain, cv=kf, scoring='r2')

        results['cvMean'] = cvScores.mean()
        results['cvStd'] = cvScores.std()
        results['cvMin'] = cvScores.min()
        results['cvMax'] = cvScores.max()

        # CV Folds (as comma-separated string for MLflow)
        results['cvFolds'] = ','.join([f'{score:.4f}' for score in cvScores])

        # Uncertainty metrics (only numeric)
        uncertaintyResults = self.calculateUncertainty(XTest, nBootstrap)
        results.update(uncertaintyResults)

        # Composite score
        compositeResults = self.calculateComposite(results)
        results.update(compositeResults)

        self.results = results
        return results

    def calculateUncertainty(self, XTest: NDArray, nBootstrap: int) -> Dict[str, float]:
        """
        Calculating uncertainty metrics (numeric only).

        :param XTest: test features.
        :param nBootstrap: number of bootstrap iterations.
        :return:
        """
        results = {}

        if hasattr(self.model, 'predict'):
            try:
                import inspect
                sig = inspect.signature(self.model.predict)
                if 'return_std' in sig.parameters:
                    yPred, yStd = self.model.predict(XTest, return_std=True)
                    piWidth = 1.96 * yStd
                    results['piMean'] = array.mean(piWidth)
                    results['piStd'] = array.std(piWidth)
                    results['piMin'] = array.min(piWidth)
                    results['piMax'] = array.max(piWidth)
                    results['yStdMean'] = array.mean(yStd)
                    results['hasUncertainty'] = 1.0
                    return results
            except:
                pass

        try:
            bootstrapResults = self.bootstrapUncertainty(XTest, nBootstrap)
            results['bootstrapMean'] = array.mean(bootstrapResults['mean'])
            results['bootstrapStd'] = array.mean(bootstrapResults['std'])
            results['bootstrapLower'] = array.mean(bootstrapResults['lower'])
            results['bootstrapUpper'] = array.mean(bootstrapResults['upper'])
            results['hasUncertainty'] = 1.0
        except Exception as e:
            results['hasUncertainty'] = 0.0

        return results

    def bootstrapUncertainty(self, XTest: NDArray, nBootstrap: int) -> Dict[str, NDArray]:
        """
        Calculating bootstrap prediction intervals.

        :param XTest: test features.
        :param nBootstrap: number of bootstrap iterations.
        :return:
        """
        predictions = []

        for _ in range(nBootstrap):
            if self.XTrain is not None and self.yTrain is not None:
                idx = array.random.choice(len(self.XTrain), len(self.XTrain), replace=True)
                XBoot = self.XTrain.iloc[idx] if hasattr(self.XTrain, 'iloc') else self.XTrain[idx]
                yBoot = self.yTrain.iloc[idx] if hasattr(self.yTrain, 'iloc') else self.yTrain[idx]

                modelCopy = clone(self.model)
                modelCopy.fit(XBoot, yBoot)
                pred = modelCopy.predict(XTest)
                predictions.append(pred)
            else:
                pred = self.model.predict(XTest)
                noise = array.random.normal(0, 0.01 * array.std(pred), len(pred))
                predictions.append(pred + noise)

        predictions = array.array(predictions)

        return {
            'mean': predictions.mean(axis=0),
            'std': predictions.std(axis=0),
            'lower': array.percentile(predictions, 2.5, axis=0),
            'upper': array.percentile(predictions, 97.5, axis=0),
        }

    def calculateComposite(self, results: Dict[str, float]) -> Dict[str, float]:
        """
        Calculating composite score for model selection.
        Based on equal weighting of normalized criteria.

        :param results: results dictionary containing metrics.
        :return:
        """
        testR2 = results.get('testR2', 0)
        gapR2 = results.get('gapR2', 1)
        cvStd = results.get('cvStd', 1)

        accuracyScore = max(0, min(testR2, 1))
        generalizationScore = max(0, 1 - min(gapR2, 1))
        stabilityScore = max(0, 1 - min(cvStd, 1))

        if results.get('hasUncertainty', 0) == 1.0 and 'piMean' in results:
            uncertaintyScore = 1 - min(results['piMean'], 1)
        else:
            uncertaintyScore = 0.5

        compositeScore = (accuracyScore + generalizationScore + stabilityScore + uncertaintyScore) / 4.0

        return {
            'compositeScore': compositeScore,
            'accuracyScore': accuracyScore,
            'generalizationScore': generalizationScore,
            'stabilityScore': stabilityScore,
            'uncertaintyScore': uncertaintyScore,
        }

    def getResults(self) -> Dict[str, float]:
        """
        Getting all evaluation results.

        :return:
        """
        return self.results
