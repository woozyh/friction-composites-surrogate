#!/usr/bin/python3.12.3

from typing              import Callable
from seaborn             import kdeplot, pairplot
from matplotlib          import pyplot as plotter
from pandas.core.generic import NDFrame
from scipy.stats         import (
    norm,
    uniform,
    laplace,
    logistic,
    probplot,
)


class GraphEDA(object):

    """
    Applying Exploratory Data Analysis from plotting paradigm.
    """

    def __init__(self, dataset: NDFrame, params: dict[str, int | str | list | float]=None) -> None:
        """
        EDA Initializer, setting meta params for matplotlib and making
        dataset more applicable by removing unnecessery columns, such
        like columns with 0 variaition.

        :param dataset: dataset which analysis will apply.
        :param params: parameters to modify plotter and dataset.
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

    def pairify(self, ) -> None:
        """
        Pairing attributes (columns) to draw them in contrast of each other.

        :param:
        :return:
        """
        pass
    
    def kdePlot(self, dataset: NDFrame) -> None:
        """
        Drawing KDE plot.

        :param dataset: refined dataset with columns which,
        has variance of > 0.
        :return:
        """
  
        fig, axes = plotter.subplots(4, 4, figsize=(25, 13))
        axes = axes.flatten()
        
        for i in range(len(dataset.columns)):

            if i < len(dataset.columns):
                kdeplot(dataset[dataset.columns[i]], color="b", fill=True, ax=axes[i], warn_singular=False, gridsize=600, alpha=0.6, linewidth=2.5)
                axes[i].set_xlabel(dataset.columns[i])
                axes[i].set_ylabel('')
                axes[i].set_title('')

        for i in range(len(dataset.columns), len(axes)):
            axes[i].set_visible(False)
            axes[i].spines['top'].set_visible(False)
            axes[i].spines['right'].set_visible(False)
            axes[i].spines['bottom'].set_visible(False)
            axes[i].spines['left'].set_visible(False)
            axes[i].tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    

        plotter.tight_layout(pad=2.0)

        plotter.show()

    def qqPlot(self, ) -> None:
        """
        Drawing qq plot.
        
        :param:
        :return:
        """
       
        distributions: list[Callable] = {
            "normal": norm,
            "laplace": laplace,
            "uniform": uniform,
            "logistic": logistic,
        }
        
        fig, axes = plotter.subplots(len(self.dataset.columns), 4, figsize=(22, 30))

        for i in range(len(self.dataset.columns)):
            for j in range(len(distributions)):

                probplot(self.dataset[self.dataset.columns[i]], dist=distributions[list(distributions.keys())[j]], plot=axes[i, j])
                if j != 0:
                    axes[i, j].set_ylabel('')
                else:
                    axes[i, j].set_ylabel(self.dataset.columns[i])
                axes[i, j].set_xlabel('')
                axes[i, j].set_title(list(distributions.keys())[j])

        plotter.tight_layout(pad=2.0)
        plotter.show()

    def boxPlot(self, ) -> None:
        """
        Drawing box plot.

        :param:
        :return:
        """
        
        fig, axes = plotter.subplots(4, 4, figsize=(18, 15))
        axes = axes.flatten()

        for i in range(self.ncols):

            if i < self.ncols:
                axes[i].boxplot(self.dataset[self.dataset.columns[i]], notch=True)
                axes[i].set_xlabel(self.dataset.columns[i])
                axes[i].set_ylabel('')
                axes[i].set_title('')

        for i in range(self.ncols, len(axes)):
            axes[i].set_visible(False)
            axes[i].spines['top'].set_visible(False)
            axes[i].spines['right'].set_visible(False)
            axes[i].spines['bottom'].set_visible(False)
            axes[i].spines['left'].set_visible(False)
            axes[i].tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    

        plotter.tight_layout(pad=2.0)
        plotter.show()

    def pairPlot(self, ) -> None:
        """
        Drawing pair plot.
        
        :param:
        :return:
        """
        
        g = pairplot(
            self.dataset,
            diag_kind='kde',
            kind='scatter',
            plot_kws={
                'color': 'steelblue',
                'alpha': 0.6,
                's': 20,
                'edgecolor': 'none'
            },
            diag_kws={
                'color': 'steelblue',
                'fill': True,
                'alpha': 0.6,
                'linewidth': 2.5
            }
        )

        for ax in g.diag_axes:
            ax.set_ylabel('')
            ax.set_xlabel('')

        axes = g.axes
        for i in range(len(axes)):
            for j in range(len(axes)):
                if i < j:
                    axes[i, j].set_xlabel('')
                    axes[i, j].set_ylabel('')
    
        plotter.tight_layout(pad=2.0)
        plotter.show()

    def histogramPlot(self, ) -> None:
        """
        Drawing histogram plot.
        
        :param:
        :return:
        """

        fig, axes = plotter.subplots(4, 4, figsize=(18, 15))
        axes = axes.flatten()

        for i in range(self.ncols):

            if i < self.ncols:
                axes[i].hist(
                    self.dataset[self.dataset.columns[i]],
                    bins=30, 
                    color='steelblue', 
                    alpha=0.7, 
                    edgecolor='white',
                    linewidth=0.5,
                )
                axes[i].set_xlabel(self.dataset.columns[i])
                axes[i].set_ylabel('')
                axes[i].set_title('')

        for i in range(self.ncols, len(axes)):
            axes[i].set_visible(False)
            axes[i].spines['top'].set_visible(False)
            axes[i].spines['right'].set_visible(False)
            axes[i].spines['bottom'].set_visible(False)
            axes[i].spines['left'].set_visible(False)
            axes[i].tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    

        plotter.tight_layout(pad=2.0)
        plotter.show()


    def draw(self, pName: str) -> None:
        """
        Drawing plots which passed with exact columns.

        :param pName: plot callable object which must draw,
        available plots are "kde", "histogram", "box", "qq", "pair".
        :return:
        """

        match pName:

            case "kde":
                variance = self.dataset.var()

                self.kdePlot(self.dataset[variance.where(variance != 0).dropna().keys()])

            case "qq":
                self.qqPlot()

            case "box":
                self.boxPlot()

            case "pair":
                self.pairPlot()

            case "histogram":
                self.histogramPlot()

            case _:
                print("No such plot found.")


class Result(object):

    """
    Applying Result analysis frin plotting paradigm.
    """

    def __init__(self, ) -> None:
        pass

