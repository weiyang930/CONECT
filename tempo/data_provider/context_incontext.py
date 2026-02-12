import pandas as pd
import numpy as np

class ContextInconFeatures:
    def __init__(self, K, S):
        """
        Initialize ContextInconFeatures.
        :param K: Number of lag features to generate.
        :param S: Step size for each lag feature.
        """
        self.K = K
        self.S = S

    def generate(self, data):
        """
        Generate lag features for the input time series.
        :param data: Time series of length [L] (numpy array or dataframe.values)
        :return: A DataFrame of shape [L, K], with leading empty positions padded with 0
        """
        L = len(data)
        lag_features = np.zeros((L, self.K))  # Initialize an [L, K] matrix

        for k in range(self.K):
            lag = (k + 1) * self.S
            if lag < L:
                lag_features[lag:, k] = data[:-lag]

        # Convert to DataFrame
        columns = [f"lag_{(k+1)*self.S}" for k in range(self.K)]
        lag_df = pd.DataFrame(lag_features, columns=columns)
        return lag_df

# Example usage
if __name__ == "__main__":
    # Example data
    data = pd.DataFrame({'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}).values.flatten()

    # Initialize the class
    generator = LagFeatureGenerator(K=3, S=2)

    # Generate lag features
    lag_features = generator.generate(data)

    # Print results
    print(lag_features)
