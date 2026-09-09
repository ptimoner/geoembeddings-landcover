import pandas as pd


def load_class_mapping(class_table_path, code_col="code", value_col="value"):
    df = pd.read_csv(class_table_path)
    return dict(zip(df[code_col], df[value_col]))


def apply_class_mapping(df, raw_col, mapping, out_col="value"):
    df = df.copy()
    df[out_col] = df[raw_col].map(mapping)
    return df
