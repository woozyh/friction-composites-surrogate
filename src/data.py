#!/usr/bin/python3.12.3


import numpy as array
from typing                import Callable
from numpy.typing          import NDArray
from pandas.core.generic   import NDFrame
from sklearn.preprocessing import KBinsDiscretizer
from os     import (
    path,
    listdir,
)
from pandas import (
    concat,
    DataFrame,
    read_csv,
    read_json,
    read_excel,
    read_pickle,
    read_parquet,
)


class DataLoader(object):

    """
    Loading Datasets from any hard location(not network, buffers, ...).
    """

    def __init__(self, basePath: str) -> None:
        """
        DataLoader Initializer, Handling datasets path and find them.

        :param basePath: Path of where datasets stored.
        :return:
        """

        try:

            if path.exists(basePath):
                self.datasets: dict = {dataset.split(".")[0]: f"{basePath}/{dataset}" for dataset in self.findDatasets(basePath)}
            else:
                raise Exception(f"This {basePath} path doesn't exists.")

        except Exception as er:
            print(er)
            exit()

    def findDatasets(self, basePath: str) -> list:
        """
        Looking for exact files inside the base path.

        :param basePath: place which must looked at.
        :return: list of exsisting datasets.
        """

        dirs: list = listdir(basePath)

        for paths in dirs[:]:
            
            if not(paths.endswith(".xlsx")):
                dirs.remove(paths)
            else:
                continue
                
        if len(dirs) == 0:
            raise Exception(f"There is no file in basePath matching '.xslx' pattern: {basePath}.")

        return dirs


class MakeFrame(object):

    """
    Making DataFrame from datasets via available pandas implementations.
    """

    dTypes: dict[str, Callable] = {
        "csv": read_csv,
        "json": read_json,
        "excel": read_excel,
        "pickle": read_pickle,
        "parquet": read_parquet,
    }

    def __init__(self, dType: str, ) -> None:
        """
        MakeFrame Initializer, Making dataframes from datasets.

        :param dType: dataset type which must be read.
        :return:
        """

        try:
            if dType in self.dTypes:
                self.dType = dType

            else:
                raise Exception(f"The dataset type which passed is not supported({dType}).")

        except Exception as er:
            print(er)
            exit()

    def cnctDataset(self, datasets: dict[str, str]) -> NDFrame:
        """
        Building dataset from set of datasets.

        :param datasets: dictionary containing path of all datasets.
        :return: data frame from all datasets.
        """

        dataFrame: NDFrame = DataFrame()
        
        for dataset in datasets:
            df = self.dTypes[self.dType](datasets[dataset])
            df["name"] = dataset.split()[1]

            dataFrame = concat([df, dataFrame])

        return dataFrame


class Discretize(object):

    """
    Discretizing dataset with some extra touching.
    """

    def __init__(self, dataset: NDFrame, params: dict[str, int | str | list | float]=None) -> None:
        """
        Initializing Discretize class, cheking the dataset is valid or not
        then prepare to transform.

        :param dataset: pandas dataframe object as dataset.
        :return:
        """

        try:
            if isinstance(dataset, NDFrame):
                self.dataset = dataset.drop(columns=params.get("dropColumns")).loc[dataset["name"] == params.get("dName")].drop(columns="name").dropna(axis=1)
                self.columns = self.dataset.columns
                self.ncols = len(self.columns)


            else:
                raise Exception("Error: The dataset which passed is not a pandas dataframe.")
            
            self.desc = KBinsDiscretizer(n_bins=params.get("n_bins"), random_state=params.get("random_state"))

        except Exception as er:
            print(er)
            exit()

    def transform(self, cols: list[str]) -> NDArray:
        """
        Transforming dataset into discrtized one.

        :param cols: columns which descritization must applied.
        :return: NDArray object containing the result.
        """

        try:
           desc  = self.desc.fit(self.dataset[cols])

        except Exception as er:
            print(er)

        return desc.transform(self.dataset[cols]).toarray()


class Preprocess(object):

    """
    Preprocessing dataset for further applications.
    """

    def __init__(self, dataset: NDFrame, params: dict[str, int | str | list | float]=None) -> None:
        """
        Initializing Preprocess class, cheking the dataset is valid or not
        then prepare to transform.

        :param dataset: pandas dataframe object as dataset.
        :return:
        """

        try:
            if isinstance(dataset, NDFrame):
                self.dataset = dataset.drop(columns=params.get("dropColumns")).loc[dataset["name"] == params.get("dName")].drop(columns="name").dropna(axis=1)
                self.columns = self.dataset.columns
                self.ncols = len(self.columns)

            else:
                raise Exception("Error: The dataset which passed is not a pandas dataframe.")

        except Exception as er:
            print(er)
            exit()

    def transform(self, func: Callable, cols: list[str], params: dict[str, any]) -> NDArray:
        """
        Applying the preprocessing with func.

        :param func: callable object which maps dataset into NDArray.
        :param params: parameters of func.
        :return: NDArray object containing the result.
        """

        try:
            result = func(**params).fit_transform(self.dataset[cols])
        except Exception as er:
            print(er)

        return result
    
