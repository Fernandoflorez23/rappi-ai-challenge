import pandas as pd


def load_data(file_path: str) -> pd.DataFrame:
    """
    Carga el archivo Excel y retorna el dataframe original
    """
    df = pd.read_excel(file_path)
    return df


def transform_to_long_format(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma el dataset de formato wide a long
    (columnas L8W...L0W → filas)
    """

    week_columns = [col for col in df.columns if "W" in col]

    df_long = df.melt(
        id_vars=["COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "METRIC"],
        value_vars=week_columns,
        var_name="WEEK",
        value_name="VALUE"
    )

    return df_long


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpieza básica del dataset
    """

    # Eliminar nulos
    df = df.dropna()

    # Normalizar nombres
    df["METRIC"] = df["METRIC"].str.strip()

    return df


def load_and_prepare_data(file_path: str) -> pd.DataFrame:
    """
    Pipeline completo
    """
    df = load_data(file_path)
    df = transform_to_long_format(df)   # melt primero
    df = df.dropna(subset=["VALUE"])    # solo eliminar VALUE nulo
    df["METRIC"] = df["METRIC"].str.strip()
    return df


def filter_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    return df[df["METRIC"] == metric]


def filter_country(df: pd.DataFrame, country: str) -> pd.DataFrame:
    return df[df["COUNTRY"] == country]

def validate_data(df: pd.DataFrame):
    assert "VALUE" in df.columns, "Falta columna VALUE"
    assert df["VALUE"].dtype in ["float64", "int64"], "VALUE no es numérico"
    assert df["WEEK"].nunique() == 9, "Semanas incompletas"

def split_orders(df: pd.DataFrame):
    df_orders = df[df["METRIC"] == "Orders"]
    df_metrics = df[df["METRIC"] != "Orders"]

    return df_metrics, df_orders