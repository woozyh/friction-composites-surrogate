#!/usr/bin/python3.12.3

from os   import path
from yaml import dump as ymldump


def writeConf(conf: dict) -> None:
    """
    Writing configuration parameters to environment.yaml.

    :param conf: dictionary containing the configuration parameters.
    :return: specifying that the operation done right or not.
    """

    envPath: str = conf["PATH"]["environment"]

    try:

        if path.exists(envPath):

            with open(envPath, "w") as yml:
                ymldump(conf, yml)

        else:
            raise Exception(f"There is no environment.yaml in this dir({envPath})")

    except Exception as er:
        print(er)

def readConf(aspect: str, name: str) -> dict:
    """
    """
    pass

def editConf(aspect: str, name: str, value: any) -> None:
    pass
