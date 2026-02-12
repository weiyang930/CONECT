import pandas as pd
import numpy as np
from sklearn.decomposition import PCA

class ContextCovFeatures:
    def __init__(self, n_components):
        """
        Initialize the PCA Dimension Reducer.
        
        Parameters:
            n_components (int): The number of dimensions (K) to reduce to.
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)

    def fit(self, dataframe):
        """
        Fit the PCA model to the input dataframe.

        Parameters:
            dataframe (pd.DataFrame): The input data with dimensions [L, N].
        """
        self.pca.fit(dataframe)

    def transform(self, dataframe):
        """
        Transform the input dataframe to the reduced dimension [L, K].

        Parameters:
            dataframe (pd.DataFrame): The input data with dimensions [L, N].

        Returns:
            pd.DataFrame: Transformed dataframe with dimensions [L, K].
        """
        reduced_data = self.pca.transform(dataframe)
        reduced_df = pd.DataFrame(reduced_data, columns=[f"PC{i+1}" for i in range(self.n_components)])
        return reduced_df

    def generate(self, dataframe):
        """
        Fit the PCA model and transform the input dataframe to the reduced dimension [L, K].

        Parameters:
            dataframe (pd.DataFrame): The input data with dimensions [L, N].

        Returns:
            pd.DataFrame: Transformed dataframe with dimensions [L, K].
        """
        reduced_data = self.pca.fit_transform(dataframe)
        reduced_df = pd.DataFrame(reduced_data, columns=[f"PC{i+1}" for i in range(self.n_components)])
        return reduced_df
