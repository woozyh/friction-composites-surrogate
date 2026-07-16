#!/usr/bin/python3.12.3


import numpy as array
from typing import Callable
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
from pandas.core.generic import NDFrameT


class DataLoader(object):

    """
    Loading Datasets from any hard location(not network, buffers, ...).
    """

    def __init__(self, basePath) -> None:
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
        
        pass

    def cnctDataset(self, datasets: dict[str, str]) -> NDFrameT:
        """
        Building dataset from set of datasets.

        :param datasets: dictionary containing path of all datasets.
        :return: data frame from all datasets.
        """

        dataFrame: NDFrameT = DataFrame()
        
        for dataset in datasets:
            df = self.dTypes[self.dType](datasets[dataset])
            df["name"] = dataset.split()[1]

            dataFrame = concat([df, dataFrame])

        return dataFrame
