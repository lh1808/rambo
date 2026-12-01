/domino/edv/pvc-hf1kundehuk/Geodaten/Nexiga/Output/Nexiga_PLZ5_2025.parquet')


"""Datetime feature engineering.

:func:`engineer_datetime_features` auto-detects ``Date``/``Datetime``
columns from the dataframe schema and decomposes each into numeric
calendar features, dropping the raw timestamp columns afterwards.
"""

import polars as pl

#: Time zone every time-zone-aware ``Datetime`` column is converted to before
#: its calendar features are extracted (the data are German).
LOCAL_TIME_ZONE: str = "Europe/Berlin"


def engineer_datetime_features(df: pl.DataFrame) -> pl.DataFrame:
    """Auto-detect date/datetime columns and engineer numeric features.

    Timestamp columns are inferred from the dataframe schema, so no
    configuration key is required. For each detected column the derived
    features are ``<col>_year``, ``<col>_month``, ``<col>_day_of_month``,
    ``<col>_day_of_week`` (ISO, Monday = 1), ``<col>_is_weekend``
    (``Boolean``; Saturday or Sunday) and, for ``Datetime`` columns only, ``<col>_hour_of_day`` and
    ``<col>_minute_of_hour``. Every raw timestamp column is dropped afterwards.

    Time-zone-aware ``Datetime`` columns are converted to
    :data:`LOCAL_TIME_ZONE` first, so the features reflect German wall-clock
    time whatever zone the column is stored in. Naive ``Datetime`` and ``Date``
    columns are taken to be local time already.

    ``<col>_year`` is only informative when the data spans more than one
    calendar year; for a single-year extract it is constant and gets
    dropped by the downstream quasi-constant column filter
    (``data_preprocessing.max_constant_ratio``), same as any other invariant
    feature.

    The engineered ``<col>_*`` features are picked up as controls downstream by
    ``classify_columns`` via prefix matching against the original
    ``data.control_variables`` name.

    Args:
        df: Input dataframe, potentially containing timestamp columns.

    Returns:
        A dataframe with engineered datetime features replacing the raw
        timestamp columns, or the original dataframe unchanged when no
        date/datetime columns are present.
    """
    ts_cols: list[str] = [
        col
        for col, dtype in zip(df.columns, df.dtypes, strict=True)
        if isinstance(dtype, pl.Datetime) or dtype == pl.Date
    ]

    if not ts_cols:
        return df

    print(
        "[engineer_datetime_features] Engineering numeric features from "
        f"detected datetime column(s): {ts_cols}"
    )

    dtype_by_col = dict(zip(df.columns, df.dtypes, strict=True))

    feature_exprs: list[pl.Expr] = []
    for ts_col in ts_cols:
        ts = pl.col(ts_col)
        dtype = dtype_by_col[ts_col]
        if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
            ts = ts.dt.convert_time_zone(LOCAL_TIME_ZONE)

        feature_exprs.extend(
            [
                ts.dt.year().cast(pl.Int16).alias(f"{ts_col}_year"),
                ts.dt.month().cast(pl.Int8).alias(f"{ts_col}_month"),
                ts.dt.day().cast(pl.Int8).alias(f"{ts_col}_day_of_month"),
                ts.dt.weekday().cast(pl.Int8).alias(f"{ts_col}_day_of_week"),
                (ts.dt.weekday() >= 6).alias(f"{ts_col}_is_weekend"),
            ]
        )

        # polars raises on .dt.hour()/.dt.minute() for a Date column.
        if isinstance(dtype, pl.Datetime):
            feature_exprs.extend(
                [
                    ts.dt.hour().cast(pl.Int8).alias(f"{ts_col}_hour_of_day"),
                    ts.dt.minute().cast(pl.Int8).alias(f"{ts_col}_minute_of_hour"),
                ]
            )

    return df.with_columns(feature_exprs).drop(ts_cols)
