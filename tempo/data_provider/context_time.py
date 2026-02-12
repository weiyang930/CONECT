import pandas as pd
import numpy as np
import holidays
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import lunarcalendar

class ContextTimeFeatures:
    def __init__(self, K=100, country='US', year_range=(2020, 2030)):
        """
        Initialize with a DataFrame containing a 'date' column and optional holiday/event settings.

        Parameters:
        df (pd.DataFrame): DataFrame with a 'date' column.
        country (str): Country for holiday calculation (default: US, others: CN, GB, CA, JP).
        year_range (tuple): Range of years to consider for holidays and events.
        """
        self.K = K
        self.holidays = self._get_holidays(country, year_range)
        self.holiday_types = list(set(self.holidays.values()))
        self.df = None  # Placeholder for DataFrame

    def load_dataframe(self, df):
        """
        Load the DataFrame containing the 'date' column.
        """
        if 'date' not in df.columns:
            raise ValueError("Input DataFrame must contain a 'date' column.")
        self.df = df

    def _get_holidays(self, country, year_range):
        """
        Fetch holiday information for the specified country and years.
        """
        all_holidays = {}
        for year in range(year_range[0], year_range[1] + 1):
            all_holidays.update(holidays.CountryHoliday(country, years=year))
        return all_holidays

    def _is_chinese_event(self, date):
        """
        Determine if a given date is a Chinese social event.
        """
        chinese_events = {
            "Double 11": (11, 11),
            "Double 12": (12, 12),
            "618 Shopping Festival": (6, 18),
        }
        lunar_events = {
            "Spring Festival": (1, 1),  # Lunar New Year (1st day of the 1st lunar month)
            "Lantern Festival": (1, 15),  # Lantern Festival (15th day of the 1st lunar month)
            "Mid-Autumn Festival": (8, 15),  # Mid-Autumn Festival (15th day of the 8th lunar month)
            "Qixi Festival": (7, 7),  # Qixi Festival (7th day of the 7th lunar month)
        }

        # Check Gregorian events
        for name, (month, day) in chinese_events.items():
            if date.month == month and date.day == day:
                return name

        # Check Lunar events
        try:
            lunar_date = lunarcalendar.Converter.Solar2Lunar(date)
            for name, (lunar_month, lunar_day) in lunar_events.items():
                if lunar_date.month == lunar_month and lunar_date.day == lunar_day:
                    return name
        except Exception:
            pass

        return None

    def _is_us_event(self, date):
        """
        Determine if a given date is a US social event.
        """
        us_events = {
            "Christmas": (12, 25),
            "Independence Day": (7, 4),
            "Halloween": (10, 31),
        }
        for name, (month, day) in us_events.items():
            if date.month == month and date.day == day:
                return name

        # Calculate Thanksgiving (4th Thursday of November)
        if date.month == 11 and date.weekday() == 3:  # Thursday
            if 22 <= date.day <= 28:
                return "Thanksgiving"

        # Calculate Black Friday (Day after Thanksgiving)
        if date.month == 11 and date.weekday() == 4:  # Friday
            if 23 <= date.day <= 29:
                return "Black Friday"

        # Calculate Cyber Monday (Monday after Black Friday)
        if date.month == 11 and date.weekday() == 0:  # Monday
            if 26 <= date.day <= 30:
                return "Cyber Monday"

        return None

    # Basic Time Features with Cyclic Encoding
    def add_year_normalized(self, base_year=2000):
        """
        Add a normalized 'year' column to the DataFrame.
        Normalize year to the range [0, 1] relative to a base year.
        """
        self.df['year_normalized'] = (self.df['date'].dt.year - base_year) / (datetime.now().year - base_year)
        return self.df

    def add_year_minmax_scaled(self):
        """
        Add a min-max scaled 'year' column to the DataFrame.
        Normalize year to the range [0, 1] based on the dataset's year range.
        """
        year_min = self.df['date'].dt.year.min()
        year_max = self.df['date'].dt.year.max()
        if year_max == year_min:
            self.df['year_scaled'] = 0.0  # Avoid division by zero
        else:
            self.df['year_scaled'] = (self.df['date'].dt.year - year_min) / (year_max - year_min)
        return self.df

    def add_month_cyclic(self):
        """Add cyclic 'month_sin' and 'month_cos' columns to the DataFrame."""
        self.df['month_sin'] = np.sin(2 * np.pi * self.df['date'].dt.month / 12)
        self.df['month_cos'] = np.cos(2 * np.pi * self.df['date'].dt.month / 12)
        return self.df

    def add_week_cyclic(self):
        """Add cyclic 'week_of_month_sin' and 'week_of_month_cos' columns to the DataFrame."""
        temp = (self.df['date'].dt.day - 1) // 7 + 1
        self.df['week_of_month_sin'] = np.sin(2 * np.pi * temp / 5)
        self.df['week_of_month_cos'] = np.cos(2 * np.pi * temp / 5)
        return self.df

    def add_weekday_cyclic(self):
        """Add cyclic 'weekday_sin' and 'weekday_cos' columns to the DataFrame."""
        self.df['weekday_sin'] = np.sin(2 * np.pi * self.df['date'].dt.weekday / 7)
        self.df['weekday_cos'] = np.cos(2 * np.pi * self.df['date'].dt.weekday / 7)
        return self.df

    def add_hour_cyclic(self):
        """Add cyclic 'hour_sin' and 'hour_cos' columns to the DataFrame."""
        self.df['hour_sin'] = np.sin(2 * np.pi * self.df['date'].dt.hour / 24)
        self.df['hour_cos'] = np.cos(2 * np.pi * self.df['date'].dt.hour / 24)
        return self.df

    def add_minute_cyclic(self):
        """Add cyclic 'minute_sin' and 'minute_cos' columns to the DataFrame."""
        self.df['minute_sin'] = np.sin(2 * np.pi * self.df['date'].dt.minute / 60)
        self.df['minute_cos'] = np.cos(2 * np.pi * self.df['date'].dt.minute / 60)
        return self.df


    def add_is_weekend(self):
        """Add an 'is_weekend' column to the DataFrame (1 for weekend, 0 for weekday)."""
        self.df['is_weekend'] = self.df['date'].dt.weekday.isin([5, 6]).astype(int)
        return self.df

    # Additional Features
    def add_season_multi_hot(self):
        """
        Add multi-hot encoded columns for each season (Spring, Summer, Autumn, Winter).
        """
        self.df['season_spring'] = (self.df['date'].dt.month.isin([3, 4, 5])).astype(int)
        self.df['season_summer'] = (self.df['date'].dt.month.isin([6, 7, 8])).astype(int)
        self.df['season_autumn'] = (self.df['date'].dt.month.isin([9, 10, 11])).astype(int)
        self.df['season_winter'] = (self.df['date'].dt.month.isin([12, 1, 2])).astype(int)
        return self.df

    def add_is_quarter_end(self):
        """Add an 'is_quarter_end' column (1 for quarter end, 0 otherwise)."""
        self.df['is_quarter_end'] = self.df['date'].dt.is_quarter_end.astype(int)
        return self.df

    def add_is_quarter_start(self):
        """Add an 'is_quarter_start' column (1 for quarter start, 0 otherwise)."""
        self.df['is_quarter_start'] = self.df['date'].dt.is_quarter_start.astype(int)
        return self.df

    def add_academic_period_multi_hot(self):
        """
        Add multi-hot encoded columns for academic periods:
        - Spring semester (Jan-Jun)
        - Summer break (Jul-Aug)
        - Fall semester (Sep-Dec)
        """
        self.df['spring_semester'] = self.df['date'].dt.month.isin([1, 2, 3, 4, 5, 6]).astype(int)
        self.df['summer_break'] = self.df['date'].dt.month.isin([7, 8]).astype(int)
        self.df['fall_semester'] = self.df['date'].dt.month.isin([9, 10, 11, 12]).astype(int)
        return self.df

    # Holiday and Social Event Features
    def add_is_holiday(self):
        """
        Add an 'is_holiday' column to the DataFrame (1 if holiday, 0 otherwise).
        """
        self.df['is_holiday'] = self.df['date'].apply(lambda x: int(x in self.holidays))
        return self.df

    def add_holiday_multi_hot(self):
        """
        Add multi-hot encoded columns for each holiday type.
        """
        for holiday in self.holiday_types:
            self.df[f'holiday_{holiday}'] = self.df['date'].apply(
                lambda x: int(self.holidays.get(x, None) == holiday)
            )
        return self.df

    def add_is_social_event(self):
        """
        Add an 'is_social_event' column indicating if the date is any social event (1 or 0).
        """
        self.df['is_social_event'] = self.df['date'].apply(
            lambda x: self._is_chinese_event(x) or self._is_us_event(x)
        ).notna().astype(int)
        #self.df['is_social_event'] = self.df['social_event'].notna().astype(int)
        return self.df

    def add_social_event_multi_hot(self):
        """
        Add multi-hot encoded columns for each social event type.
        """
        all_events = ["Double 11", "Double 12", "618 Shopping Festival", "Spring Festival", "Lantern Festival", "Mid-Autumn Festival", "Qixi Festival",
                      "Christmas", "Independence Day", "Halloween", "Thanksgiving", "Black Friday", "Cyber Monday"]
        for event in all_events:
            self.df[f'social_event_{event}'] = self.df['social_event'].apply(
                lambda x: 1 if x == event else 0
            )
        return self.df

    def generate(self):
        """
        Apply all basic time, holiday, and social event features to the DataFrame.
        """
        self.add_year_minmax_scaled()              #add_year_minmax_scaled
        self.add_month_cyclic()
        self.add_week_cyclic()
        self.add_weekday_cyclic()
        self.add_hour_cyclic()
        self.add_minute_cyclic()
        self.add_is_weekend()
        self.add_season_multi_hot()
        self.add_is_holiday()                   #self.add_holiday_multi_hot()
        self.add_is_social_event()              #self.add_social_event_multi_hot()
        '''
        self.add_is_quarter_end()
        self.add_is_quarter_start()
        self.add_academic_period_multi_hot()
        '''
        self.df = self.df.drop(columns=['date'])
        self.df = self.df.iloc[:, :self.K]
        return self.df

# Example usage:
# df_stamp['date'] = pd.to_datetime(df_stamp['date'])
# features = ContextTimeFeatures(df_stamp)
# df_with_features = features.generate()
# print(df_with_features.head())

if __name__ == "__main__":
    # Create a sample DataFrame with date range
    date_range = pd.date_range(start="2023-12-22", end="2023-12-28", freq="D")
    df = pd.DataFrame({'date': date_range})
    df['date'] = pd.to_datetime(df['date'])

    # Initialize ContextTimeFeatures
    features = ContextTimeFeatures()
    features.load_dataframe(df)

    df_with_features = features.generate()
    print(df_with_features.head())