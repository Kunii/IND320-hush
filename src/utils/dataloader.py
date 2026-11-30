from pathlib import Path
import pandas as pd
import streamlit as st

class ReservoirData:
    """Legacy loader for ``reservoirs.csv``, still imported by the CA1 notebook."""
    
    def __init__(self, csv_filename: str = "reservoirs.csv"):
        self.csv_filename: str = csv_filename
        self.repo_root: Path = Path(__file__).parent.parent.parent # src/utils -> repo root
        self.csv_path: Path = self.repo_root / "data" / self.csv_filename

    def load_csv_raw(self) -> pd.DataFrame:
        """Load the CSV unchanged; raise ``FileNotFoundError`` when it is missing."""
        
        if not self.csv_path.exists():
            raise FileNotFoundError(self.csv_path)
        
        return pd.read_csv(self.csv_path)

    @st.cache_data
    def load_csv_raw_cached(_self) -> pd.DataFrame: # _self keeps the instance out of the cache key
        """Streamlit-cached form of :meth:`load_csv_raw`."""
        return _self.load_csv_raw()

    def load_csv(self) -> pd.DataFrame:
        """Load the CSV with English lowercase column names and explicit dtypes."""

        df: pd.DataFrame = self.load_csv_raw()

        df_raw_shape: tuple[int, int] = df.shape

        df = self.csv_nob_to_eng(df)
        df = self.set_df_dtypes(df)

        if df.shape != df_raw_shape: # a rename or cast must never move rows
            raise ValueError(f"DataFrame shape changed after processing: {df_raw_shape} -> {df.shape}")

        return df
    
    @st.cache_data
    def load_csv_cached(_self) -> pd.DataFrame: # _self keeps the instance out of the cache key
        """Streamlit-cached form of :meth:`load_csv`."""
        return _self.load_csv()

    def csv_nob_to_eng(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rename the Norwegian source columns to English lowercase names."""

        col_mapping: dict[str, str] = {
            "dato_Id": "date",
            "omrType": "area_type",
            "omrnr": "area_number",
            "iso_aar": "iso_year",
            "iso_uke": "iso_week",
            "fyllingsgrad": "water_level",
            "kapasitet_TWh": "twh_cap",
            "fylling_TWh": "twh_fill",
            "neste_Publiseringsdato": "next_publication_date",
            "fyllingsgrad_forrige_uke": "water_level_prev_week",
            "endring_fyllingsgrad": "water_level_change"
        }
        
        return df.rename(columns=col_mapping)
    
    def set_df_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cast every column to the dtype the loader promises."""

        df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
        df['area_type'] = df['area_type'].astype(str)
        df['area_number'] = df['area_number'].astype(int)
        df['iso_year'] = df['iso_year'].astype(int)
        df['iso_week'] = df['iso_week'].astype(int)
        df['water_level'] = df['water_level'].astype(float)
        df['twh_cap'] = df['twh_cap'].astype(float)
        df['twh_fill'] = df['twh_fill'].astype(float)
        df['next_publication_date'] = pd.to_datetime(df['next_publication_date'], format='%Y-%m-%dT%H:%M:%S')
        df['water_level_prev_week'] = df['water_level_prev_week'].astype(float)
        df['water_level_change'] = df['water_level_change'].astype(float)
        
        return df
    
    def filter_by_months(self, df: pd.DataFrame, month_count: int) -> pd.DataFrame:
        """Keep the first ``month_count`` months of data, end month included."""
        min_date = df['date'].min().to_period('M').to_timestamp()
        last_date = min_date + pd.DateOffset(months=month_count)

        return df.loc[(df['date'] >= min_date) & (df['date'] <= last_date)]