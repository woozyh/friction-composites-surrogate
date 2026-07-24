#!/usr/bin/python3.12.3


from numpy                 import array
from pandas                import DataFrame
from sklearn.ensemble      import IsolationForest
from sklearn.neighbors     import LocalOutlierFactor
from pandas.core.generic   import NDFrame
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats         import (
    kstest,
    shapiro,
    pearsonr,
    anderson,
    spearmanr,
    kendalltau,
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
    
    def __init__(self, ) -> None:
        pass

