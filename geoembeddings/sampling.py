import pandas as pd


def drop_rare_classes(df, class_col, min_count=None, min_frac=None):
    """Drop rows whose class is under-represented (paper: <30 obs for Bern/Manaus, <1% for Madrid)."""
    if min_count is not None:
        counts = df[class_col].value_counts()
        rare = counts[counts < min_count].index
    elif min_frac is not None:
        fracs = df[class_col].value_counts(normalize=True)
        rare = fracs[fracs < min_frac].index
    else:
        return df
    return df[~df[class_col].isin(rare)].reset_index(drop=True)


def stratified_budget_sample(df, strat_col, n_total, random_state=42):
    """Proportionally subsample down to a fixed budget, preserving `strat_col` class balance."""
    if n_total is None or n_total >= len(df):
        return df.reset_index(drop=True)

    class_props = df[strat_col].value_counts(normalize=True)
    parts = []
    for cls, prop in class_props.items():
        n_cls = max(1, int(round(prop * n_total)))
        parts.append(df[df[strat_col] == cls].sample(n=n_cls, random_state=random_state))

    sampled = pd.concat(parts)
    n_final = min(n_total, len(sampled))
    return sampled.sample(n=n_final, random_state=random_state).reset_index(drop=True)
