#!/usr/bin/python3.12.3

from utils.yml  import writeConf
from utils.conf import YAML_CONF
from os         import (
    path,
    getcwd,
)


class Setup(object):

    def __init__(self, basePath: str) -> None:
        """
        Initializing Setup class, handling yaml setup and import setups.

        :param basePath: main located prject path.
        :return:
        """

        try:
            if path.exists(basePath):
                self.basePath = basePath
            else:
                raise Exception(f"The basepath which you set deos not exist. {basePath}")

        except Exception as er:
            print(er)
            exit()

    def setupRequirements(self,) -> None:
        """
        Checking the requirements existency.
        
        :param:
        :return:
        """

        print("\nTry: \n\tpip install -r requirements.txt\nbefore launching run.py\n\n")
        
    def setupYaml(self,) -> None:
        """
        Writing into yaml file for first time.

        :param:
        :return:
        """

        YAML_CONF["PATH"]["environment"] = f"{self.basePath}/environment.yaml"
        
        writeConf(YAML_CONF)
        print("\n\nyaml setup completed.\n")

if __name__ == "__main__":

    setup = Setup(basePath=getcwd())

    setup.setupYaml()
    setup.setupRequirements()

