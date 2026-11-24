"""Bootstrap confidence intervals and a paired TESSERA-vs-AlphaEarth significance test.

Reviewer asks addressed (see ANALYSIS_ACTION_PLAN.md item 2):
  - RSASE-D Major Scientific Comment #8 / Suggested Revision Package #5: report
    uncertainty (bootstrap CIs) and a statistical comparison (McNemar-type) since the
    TESSERA vs AlphaEarth differences are small.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def parse_hyperparams_file(path):
    """Parse the `key: value` text files saved by evaluate.save_params into a dict
    with proper Python types (so they can be fed straight back into RandomForestClassifier).
    """
    params = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if value == "None":
            params[key] = None
        elif re.fullmatch(r"-?\d+", value):
            params[key] = int(value)
        elif re.fullmatch(r"-?\d+\.\d+", value):
            params[key] = float(value)
        else:
            params[key] = value  # e.g. 'sqrt', 'log2', 'balanced', 'balanced_subsample'
    return params


def load_best_params(results_dir):
    stage1 = parse_hyperparams_file(Path(results_dir) / "best_hyperparameters_stage1.txt")
    stage2 = parse_hyperparams_file(Path(results_dir) / "best_hyperparameters_stage2.txt")
    return {**stage1, **stage2}


def refit_test_model(results_dir, X_train, y_train, random_state=42, n_jobs=2):
    """Rebuild the exact model GridSearchCV selected (same hyperparameters, same train
    split), fit on the train split only, so we have held-out test predictions to bootstrap
    - the saved best_model.pkl is refit on train+test combined and has no held-out data.
    """
    params = load_best_params(results_dir)
    model = RandomForestClassifier(**params, random_state=random_state, n_jobs=n_jobs)
    model.fit(X_train, y_train)
    return model


def bootstrap_ci(y_true, y_pred, n_boot=1000, random_state=42, ci=(2.5, 97.5)):
    """Per-point bootstrap resampling of the test set (standard approach for an i.i.d.
    random-split test set; use a block-bootstrap instead for spatial-block test sets).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    rng = np.random.default_rng(random_state)

    boot_f1, boot_acc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_f1.append(f1_score(y_true[idx], y_pred[idx], average="macro"))
        boot_acc.append(accuracy_score(y_true[idx], y_pred[idx]))

    return {
        "f1_macro_mean": float(np.mean(boot_f1)),
        "f1_macro_ci": tuple(float(v) for v in np.percentile(boot_f1, ci)),
        "accuracy_mean": float(np.mean(boot_acc)),
        "accuracy_ci": tuple(float(v) for v in np.percentile(boot_acc, ci)),
        "n_boot": n_boot,
        "n_test": n,
    }


def _block_index(blocks):
    """Row indices of each spatial block, for resampling whole blocks."""
    blocks = pd.Series(np.asarray(blocks))
    return [np.asarray(ix) for ix in blocks.groupby(blocks).indices.values()]


def block_bootstrap_ci(y_true, y_pred, blocks, n_boot=1000, random_state=42, ci=(2.5, 97.5)):
    """Block bootstrap for spatial-block test sets (RSASE-D round 2, Reviewer #2): whole
    spatial blocks are resampled with replacement, so that the spatial dependence between
    points of the same block is kept and the CI is not underestimated.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    members = _block_index(blocks)
    rng = np.random.default_rng(random_state)

    boot_f1, boot_acc = [], []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), size=len(members))])
        boot_f1.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
        boot_acc.append(accuracy_score(y_true[idx], y_pred[idx]))

    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro_ci": tuple(float(v) for v in np.percentile(boot_f1, ci)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_ci": tuple(float(v) for v in np.percentile(boot_acc, ci)),
        "n_boot": n_boot,
        "n_test": int(len(y_true)),
        "n_blocks": len(members),
    }


def paired_block_bootstrap(y_true, y_pred_a, y_pred_b, blocks, n_boot=1000, random_state=42,
                           ci=(2.5, 97.5)):
    """Paired comparison of two models on the same test points, replacing McNemar (which
    assumes independent points): the same resampled blocks are scored for both models, and
    the CI of the difference A - B in accuracy and macro-F1 is reported. The two-sided
    p-value is twice the share of resampled differences on the other side of zero.
    """
    y_true, a, b = np.asarray(y_true), np.asarray(y_pred_a), np.asarray(y_pred_b)
    members = _block_index(blocks)
    rng = np.random.default_rng(random_state)

    def scores(idx):
        return (accuracy_score(y_true[idx], a[idx]) - accuracy_score(y_true[idx], b[idx]),
                f1_score(y_true[idx], a[idx], average="macro", zero_division=0)
                - f1_score(y_true[idx], b[idx], average="macro", zero_division=0))

    d_acc, d_f1 = scores(np.arange(len(y_true)))
    boot = np.array([scores(np.concatenate([members[k] for k in rng.integers(0, len(members), size=len(members))]))
                     for _ in range(n_boot)])

    def p_two_sided(v):
        return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))

    return {
        "n_points": int(len(y_true)),
        "n_blocks": len(members),
        "diff_accuracy": float(d_acc),
        "diff_accuracy_ci": tuple(float(v) for v in np.percentile(boot[:, 0], ci)),
        "p_accuracy": p_two_sided(boot[:, 0]),
        "diff_f1_macro": float(d_f1),
        "diff_f1_macro_ci": tuple(float(v) for v in np.percentile(boot[:, 1], ci)),
        "p_f1_macro": p_two_sided(boot[:, 1]),
        "n_boot": n_boot,
    }


def mcnemar_test(y_true, y_pred_a, y_pred_b):
    """Paired significance test on whether model A and model B differ, based on the
    2x2 table of (both correct / A only / B only / both wrong) over the SAME points.
    Returns both the exact binomial test (valid at any sample size) and the classic
    continuity-corrected chi-square statistic (reported for comparability with prior
    literature).
    """
    y_true = np.asarray(y_true)
    correct_a = np.asarray(y_pred_a) == y_true
    correct_b = np.asarray(y_pred_b) == y_true

    only_a = int(np.sum(correct_a & ~correct_b))   # A right, B wrong
    only_b = int(np.sum(~correct_a & correct_b))   # B right, A wrong
    n_discordant = only_a + only_b

    if n_discordant == 0:
        exact_p = 1.0
        chi2_stat, chi2_p = 0.0, 1.0
    else:
        exact_p = binomtest(only_a, n_discordant, 0.5).pvalue
        chi2_stat = (abs(only_a - only_b) - 1) ** 2 / n_discordant
        chi2_p = float(chi2.sf(chi2_stat, df=1))

    return {
        "n_points": int(len(y_true)),
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "n_discordant": n_discordant,
        "exact_binomial_p": float(exact_p),
        "chi2_statistic": float(chi2_stat),
        "chi2_p": chi2_p,
    }


def format_block_report(region, block_results, paired_result):
    lines = [f"Block-bootstrap uncertainty & paired comparison — {region}", "=" * 40, ""]
    for embedding, s in block_results.items():
        lines.append(f"[{embedding}] block bootstrap 95% CI (n_boot={s['n_boot']}, "
                     f"n_test={s['n_test']}, n_blocks={s['n_blocks']})")
        lines.append(f"  F1-macro: {s['f1_macro']:.3f} (95% CI: {s['f1_macro_ci'][0]:.3f}-{s['f1_macro_ci'][1]:.3f})")
        lines.append(f"  Accuracy: {s['accuracy']:.3f} (95% CI: {s['accuracy_ci'][0]:.3f}-{s['accuracy_ci'][1]:.3f})")
        lines.append("")
    p = paired_result
    lines.append(f"TESSERA - AlphaEarth, paired block bootstrap ({p['n_points']} points, {p['n_blocks']} blocks)")
    lines.append(f"  d accuracy: {p['diff_accuracy']:+.3f} (95% CI: {p['diff_accuracy_ci'][0]:+.3f} to "
                 f"{p['diff_accuracy_ci'][1]:+.3f}), p = {p['p_accuracy']:.3f}")
    lines.append(f"  d F1-macro: {p['diff_f1_macro']:+.3f} (95% CI: {p['diff_f1_macro_ci'][0]:+.3f} to "
                 f"{p['diff_f1_macro_ci'][1]:+.3f}), p = {p['p_f1_macro']:.3f}")
    lines.append("")
    return "\n".join(lines)


def format_report(region, bootstrap_results, mcnemar_result):
    lines = [f"Uncertainty & significance report — {region}", "=" * 40, ""]
    for embedding, stats in bootstrap_results.items():
        lines.append(f"[{embedding}] bootstrap 95% CI (n_boot={stats['n_boot']}, n_test={stats['n_test']})")
        f1lo, f1hi = stats["f1_macro_ci"]
        acclo, acchi = stats["accuracy_ci"]
        lines.append(f"  F1-macro: {stats['f1_macro_mean']:.3f} (95% CI: {f1lo:.3f}-{f1hi:.3f})")
        lines.append(f"  Accuracy: {stats['accuracy_mean']:.3f} (95% CI: {acclo:.3f}-{acchi:.3f})")
        lines.append("")

    lines.append("TESSERA vs AlphaEarth paired test (McNemar, on shared test points)")
    lines.append(f"  n paired points: {mcnemar_result['n_points']}")
    lines.append(f"  TESSERA-only-correct: {mcnemar_result['only_a_correct']} | "
                  f"AlphaEarth-only-correct: {mcnemar_result['only_b_correct']}")
    lines.append(f"  exact binomial p-value: {mcnemar_result['exact_binomial_p']:.4f}")
    lines.append(f"  chi2 (continuity-corrected) p-value: {mcnemar_result['chi2_p']:.4f}")
    lines.append("")
    return "\n".join(lines)
