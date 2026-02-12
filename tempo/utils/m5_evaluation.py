import numpy as np
import pandas as pd
from typing import Union
from sklearn.metrics import mean_absolute_error, mean_squared_error
#from tqdm.notebook import tqdm
from tqdm import tqdm

def calc_eval_metric(y_pred, y_true):
    eval_metrics = dict()

    for index in y_true.index:
        eval_metrics_by_id = dict()

        eval_metrics_by_id["mae"] = mean_absolute_error(
            y_true.loc[index, :], y_pred.loc[index, :]
        )
        eval_metrics_by_id["rmse"] = np.sqrt(
            mean_squared_error(y_true.loc[index, :], y_pred.loc[index, :])
        )
        eval_metrics_by_id["smape"] = mean_absolute_percentage_error(
            y_true.loc[index, :], y_pred.loc[index, :], is_symmetric=True
        )
        eval_metrics_by_id["mase"] = mean_absolute_scaled_error(
            y_true.loc[index, :], y_pred.loc[index, :]
        )

        eval_metrics[index] = eval_metrics_by_id

    return pd.DataFrame(eval_metrics).T


def mean_absolute_percentage_error(y_true, y_pred, is_symmetric=False):
    if is_symmetric:
        return np.nanmean(2 * np.abs((y_true - y_pred) / (y_true + y_pred)))
    else:
        return np.nanmean(p.abs((y_true - y_pred) / y_true))


def mean_absolute_scaled_error(y_true, y_pred, seasonality=1):
    naive_forecast = y_true[:-seasonality]
    denominator = mean_absolute_error(y_true[seasonality:], naive_forecast)
    return (
        mean_absolute_error(y_true, y_pred) / denominator
        if denominator > 0.0
        else np.nan
    )


class WRMSSEEvaluator(object):
    def __init__(
        self,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        calendar: pd.DataFrame,
        selling_prices: pd.DataFrame,
        test_steps: int,
    ):
        train = df_train.copy()
        test = df_test.copy()
        # import pdb; pdb.set_trace()
        target = train.loc[:, train.columns.str.startswith("d_")]
        train_target_columns = target.columns.tolist()
        weight_columns = target.iloc[:, -test_steps:].columns.tolist()
        train["all_id"] = 0
        key_columns = train.loc[:, ~train.columns.str.startswith("d_")].columns.tolist()
        test_target_columns = test.loc[
            :, test.columns.str.startswith("d_")
        ].columns.tolist()

        if not all([column in test.columns for column in key_columns]):
            test = pd.concat([train[key_columns], test], axis=1, sort=False)

        self.train = train
        self.test = test
        self.calendar = calendar
        self.selling_prices = selling_prices
        self.weight_columns = weight_columns
        self.key_columns = key_columns
        self.test_target_columns = test_target_columns

        sales_weights = self.get_sales_weight()

        self.group_ids = (
            "all_id",
            "state_id",
            "store_id",
            "cat_id",
            "dept_id",
            ["state_id", "cat_id"],
            ["state_id", "dept_id"],
            ["store_id", "cat_id"],
            ["store_id", "dept_id"],
            "item_id",
            ["item_id", "state_id"],
            ["item_id", "store_id"],
        )

        for i, group_id in enumerate(tqdm(self.group_ids)):
            train_total_quantities = train.groupby(group_id)[train_target_columns].sum()
            scale = []
            for _, row in train_total_quantities.iterrows():
                series = row.values[np.argmax(row.values != 0) :]
                scale.append(((series[1:] - series[:-1]) ** 2).mean())
            setattr(self, f"level-{i + 1}_scale", np.array(scale))
            setattr(
                self, f"level-{i + 1}_train_total_quantities", train_total_quantities
            )
            setattr(
                self,
                f"level-{i + 1}_test_total_quantities",
                test.groupby(group_id)[test_target_columns].sum(),
            )
            level_weight = (
                sales_weights.groupby(group_id)[weight_columns].sum().sum(axis=1)
            )
            setattr(self, f"level-{i + 1}_weight", level_weight / level_weight.sum())

    def get_sales_weight(self) -> pd.DataFrame:
        day_to_week = self.calendar.set_index("d")["wm_yr_wk"].to_dict()
        sales_weights = self.train[
            ["item_id", "store_id"] + self.weight_columns
        ].set_index(["item_id", "store_id"])
        sales_weights = (
            sales_weights.stack()
            .reset_index()
            .rename(columns={"level_2": "d", 0: "value"})
        )
        sales_weights["wm_yr_wk"] = sales_weights["d"].map(day_to_week)

        sales_weights = sales_weights.merge(
            self.selling_prices, how="left", on=["item_id", "store_id", "wm_yr_wk"]
        )
        sales_weights["value"] = sales_weights["value"] * sales_weights["sell_price"]
        sales_weights = sales_weights.set_index(["item_id", "store_id", "d"]).unstack(
            level=2
        )["value"]
        sales_weights = sales_weights.loc[
            zip(self.train["item_id"], self.train["store_id"]), :
        ].reset_index(drop=True)
        sales_weights = pd.concat(
            [self.train[self.key_columns], sales_weights], axis=1, sort=False
        )
        return sales_weights

    def rmsse(self, prediction: pd.DataFrame, level: int) -> pd.Series:
        test_total_quantities = getattr(self, f"level-{level}_test_total_quantities")
        score = ((test_total_quantities - prediction) ** 2).mean(axis=1)
        scale = getattr(self, f"level-{level}_scale")
        return (score / scale).map(np.sqrt)

    def score(self, predictions: Union[pd.DataFrame, np.ndarray]) -> float:
        assert self.test[self.test_target_columns].shape == predictions.shape

        if isinstance(predictions, np.ndarray):
            predictions = pd.DataFrame(predictions, columns=self.test_target_columns)

        predictions = pd.concat(
            [self.test[self.key_columns], predictions], axis=1, sort=False
        )
        # import pdb; pdb.set_trace()

        all_scores = []
        for i, group_id in enumerate(self.group_ids):
            level_scores = self.rmsse(
                predictions.groupby(group_id)[self.test_target_columns].sum(), i + 1
            )
            weight = getattr(self, f"level-{i + 1}_weight")
            level_scores = pd.concat([weight, level_scores], axis=1, sort=False).prod(
                axis=1
            )
            all_scores.append(level_scores.sum())
            print(f"Level {i+1} total score: {level_scores.sum()}\n")
        return all_scores   #np.mean(all_scores)


class WRMSSEEvaluator2(object):
    def __init__(self, train_df: pd.DataFrame, valid_df: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, test_steps: int):
        train_y = train_df.loc[:, train_df.columns.str.startswith('d_')]
        train_target_columns = train_y.columns.tolist()
        weight_columns = train_y.iloc[:, -28:].columns.tolist()

        train_df['all_id'] = 0

        id_columns = train_df.loc[:, ~train_df.columns.str.startswith('d_')].columns.tolist()
        valid_target_columns = valid_df.loc[:, valid_df.columns.str.startswith('d_')].columns.tolist()

        if not all([c in valid_df.columns for c in id_columns]):
            valid_df = pd.concat([train_df[id_columns], valid_df], axis=1, sort=False)

        self.train_df = train_df
        self.valid_df = valid_df
        self.calendar = calendar
        self.prices = prices

        self.weight_columns = weight_columns
        self.id_columns = id_columns
        self.valid_target_columns = valid_target_columns

        weight_df = self.get_weight_df()

        self.group_ids = (
            'all_id',
            'state_id',
            'store_id',
            'cat_id',
            'dept_id',
            ['state_id', 'cat_id'],
            ['state_id', 'dept_id'],
            ['store_id', 'cat_id'],
            ['store_id', 'dept_id'],
            'item_id',
            ['item_id', 'state_id'],
            ['item_id', 'store_id']
        )

        for i, group_id in enumerate(tqdm(self.group_ids)):
            train_y = train_df.groupby(group_id)[train_target_columns].sum()
            scale = []
            for _, row in train_y.iterrows():
                series = row.values[np.argmax(row.values != 0):]
                scale.append(((series[1:] - series[:-1]) ** 2).mean())
            setattr(self, f'lv{i + 1}_scale', np.array(scale))
            setattr(self, f'lv{i + 1}_train_df', train_y)
            setattr(self, f'lv{i + 1}_valid_df', valid_df.groupby(group_id)[valid_target_columns].sum())

            lv_weight = weight_df.groupby(group_id)[weight_columns].sum().sum(axis=1)
            setattr(self, f'lv{i + 1}_weight', lv_weight / lv_weight.sum())

    def get_weight_df(self) -> pd.DataFrame:
        day_to_week = self.calendar.set_index('d')['wm_yr_wk'].to_dict()
        weight_df = self.train_df[['item_id', 'store_id'] + self.weight_columns].set_index(['item_id', 'store_id'])
        weight_df = weight_df.stack().reset_index().rename(columns={'level_2': 'd', 0: 'value'})
        weight_df['wm_yr_wk'] = weight_df['d'].map(day_to_week)

        weight_df = weight_df.merge(self.prices, how='left', on=['item_id', 'store_id', 'wm_yr_wk'])
        weight_df['value'] = weight_df['value'] * weight_df['sell_price']
        weight_df = weight_df.set_index(['item_id', 'store_id', 'd']).unstack(level=2)['value']
        weight_df = weight_df.loc[zip(self.train_df.item_id, self.train_df.store_id), :].reset_index(drop=True)
        weight_df = pd.concat([self.train_df[self.id_columns], weight_df], axis=1, sort=False)
        return weight_df

    def rmsse(self, valid_preds: pd.DataFrame, lv: int) -> pd.Series:
        valid_y = getattr(self, f'lv{lv}_valid_df')
        score = ((valid_y - valid_preds) ** 2).mean(axis=1)
        scale = getattr(self, f'lv{lv}_scale')
        return (score / scale).map(np.sqrt)

    def score(self, valid_preds: Union[pd.DataFrame, np.ndarray]) -> float:
        assert self.valid_df[self.valid_target_columns].shape == valid_preds.shape

        if isinstance(valid_preds, np.ndarray):
            valid_preds = pd.DataFrame(valid_preds, columns=self.valid_target_columns)

        valid_preds = pd.concat([self.valid_df[self.id_columns], valid_preds], axis=1, sort=False)

        all_scores = []
        for i, group_id in enumerate(self.group_ids):
            lv_scores = self.rmsse(valid_preds.groupby(group_id)[self.valid_target_columns].sum(), i + 1)
            weight = getattr(self, f'lv{i + 1}_weight')
            lv_scores = pd.concat([weight, lv_scores], axis=1, sort=False).prod(axis=1)
            all_scores.append(lv_scores.sum())
            print(f"Level {i+1} total score: {lv_scores.sum()}\n")
        return all_scores  # np.mean(all_scores)