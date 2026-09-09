from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

STAGE2_GRID = {
    "n_estimators": [400, 800, 1200],
    "min_samples_split": [2, 10],
    "class_weight": [None, "balanced", "balanced_subsample"],
}


def two_stage_grid_search(X_train, y_train, groups=None, n_jobs=2, cv_splits=5,
                           random_state=42, verbose=1):
    """Two-stage hyperparameter search (paper section 2.4.1):
    stage 1 tunes tree structure, stage 2 tunes forest size / class weighting.
    If `groups` is given, cross-validation is spatially blocked (StratifiedGroupKFold)
    instead of plain stratified k-fold.

    Parallelism is applied at exactly one level: `GridSearchCV` (via `n_jobs`). The
    Random Forest itself is always fit with n_jobs=1 - nesting joblib parallelism
    (forest inside grid search) multiplies out worker processes and was observed to
    leak memory/processes across the ~300 fits of a full run until the OS OOM-killed it.
    """
    n_features = X_train.shape[1]
    cv = (
        StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        if groups is not None else cv_splits
    )

    rf_base = RandomForestClassifier(
        random_state=random_state, n_jobs=1, oob_score=False, bootstrap=True
    )
    param_grid_stage1 = {
        "max_features": [
            "sqrt", "log2",
            max(1, n_features // 16), max(1, n_features // 8), max(1, n_features // 4),
        ],
        "max_depth": [None, 20, 40],
        "min_samples_leaf": [1, 5, 10],
    }
    grid1 = GridSearchCV(
        rf_base, param_grid_stage1, cv=cv, scoring="f1_macro", n_jobs=n_jobs, verbose=verbose
    )
    grid1.fit(X_train, y_train, groups=groups)

    rf_stage2_base = RandomForestClassifier(
        **grid1.best_params_, random_state=random_state, n_jobs=1, bootstrap=True
    )
    grid2 = GridSearchCV(
        rf_stage2_base, STAGE2_GRID, cv=cv, scoring="f1_macro", n_jobs=n_jobs, verbose=verbose
    )
    grid2.fit(X_train, y_train, groups=groups)

    return grid2.best_estimator_, grid1.best_params_, grid2.best_params_


def refit_final_model(best_estimator, X, y, n_jobs=2):
    # Not nested inside GridSearchCV, so parallelizing this single fit is safe.
    params = {**best_estimator.get_params(), "n_jobs": n_jobs}
    final_model = RandomForestClassifier(**params)
    final_model.fit(X, y)
    return final_model
