"""Phase 3 statistical helpers specified in Design V3.2 section 2.1.

Only NumPy/pandas/SciPy/statsmodels and the standard library are used. No hidden
imputation, ridge regularization, row filtering for VIF or feature selection.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _patterns(values):
    observed, inverse = np.unique(~np.isnan(values), axis=0, return_inverse=True)
    groups = []
    for number, mask in enumerate(observed):
        columns = np.flatnonzero(mask)
        if not len(columns):
            continue
        block = values[inverse == number][:, columns]
        groups.append({"observed": columns, "missing": np.flatnonzero(~mask),
                       "bits": "".join("1" if v else "0" for v in mask),
                       "n": len(block), "sum": block.sum(axis=0), "cross": block.T @ block})
    return groups


def _inverse(matrix):
    singular = np.linalg.matrix_rank(matrix) < len(matrix)
    return (np.linalg.pinv(matrix) if singular else np.linalg.solve(matrix, np.eye(len(matrix)))), singular


def _em_gaussian(values):
    """ML Gaussian EM on the supplied scale; private access supports test (4).

    Pattern sufficient statistics implement the same E-step as filling each
    row's conditional mean and adding its conditional covariance. This avoids
    repeated per-row loops. Complete data must produce covariance divided by n.
    """
    values = np.asarray(values, dtype=float)
    n, p = values.shape
    groups = _patterns(values)
    mean = np.nanmean(values, axis=0)
    covariance = np.diag(np.nanvar(values, axis=0, ddof=0))
    log_likelihood = []
    converged = False
    for iteration in range(1, 201):
        first = np.zeros(p)
        second = np.zeros((p, p))
        likelihood = 0.0
        for group in groups:
            observed, missing, count = group["observed"], group["missing"], group["n"]
            oo = covariance[np.ix_(observed, observed)]
            inverse, singular = _inverse(oo)
            transform = np.zeros((p, len(observed)))
            transform[observed, np.arange(len(observed))] = 1.0
            offset = np.zeros(p)
            conditional = np.zeros((p, p))
            if len(missing):
                regression = covariance[np.ix_(missing, observed)] @ inverse
                transform[missing] = regression
                offset[missing] = mean[missing] - regression @ mean[observed]
                conditional[np.ix_(missing, missing)] = (
                    covariance[np.ix_(missing, missing)]
                    - regression @ covariance[np.ix_(observed, missing)]
                )
            transformed_sum = transform @ group["sum"]
            first += transformed_sum + count * offset
            second += (transform @ group["cross"] @ transform.T
                       + np.outer(transformed_sum, offset) + np.outer(offset, transformed_sum)
                       + count * (np.outer(offset, offset) + conditional))
            sign, logdet = np.linalg.slogdet(oo)
            if singular or sign <= 0:
                likelihood = np.nan
            elif np.isfinite(likelihood):
                mu = mean[observed]
                centered_cross = (group["cross"] - np.outer(group["sum"], mu)
                                  - np.outer(mu, group["sum"]) + count * np.outer(mu, mu))
                likelihood -= 0.5 * (count * (len(observed) * np.log(2 * np.pi) + logdet)
                                     + np.trace(inverse @ centered_cross))
        log_likelihood.append(likelihood)
        updated_mean = first / n
        updated_covariance = second / n - np.outer(updated_mean, updated_mean)
        updated_covariance = (updated_covariance + updated_covariance.T) / 2
        change_mean = np.max(np.abs(updated_mean - mean))
        change_covariance = np.max(np.abs(updated_covariance - covariance))
        mean, covariance = updated_mean, updated_covariance
        if change_mean < 1e-6 and change_covariance < 1e-6:
            converged = True
            break
    singular_patterns = [group["bits"] for group in groups
                         if np.linalg.matrix_rank(covariance[np.ix_(group["observed"], group["observed"])] ) < len(group["observed"])]
    return {"mean": mean, "covariance": covariance, "converged": converged,
            "n_iter": iteration, "singular_patterns": singular_patterns,
            "log_likelihood": np.asarray(log_likelihood), "groups": groups,
            "max_delta_mean": change_mean, "max_delta_covariance": change_covariance}


def little_mcar_test(X):
    """Return (d2, df, p, converged, n_iter, singular_patterns), per V3.2.

    Standardize using observed means and population standard deviations. An
    all-missing row is ignored; an all-missing column is unidentifiable and raises
    ValueError. Constant columns stay in the test and trigger singular diagnostics
    instead of silently changing p/df. Pattern bits use 1=observed, 0=missing.
    """
    if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
        raise ValueError("X must be a numeric DataFrame with unique columns")
    if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X):
        raise ValueError("Little's test requires numeric columns only")
    values = X.to_numpy(dtype=float, copy=True)
    if values.ndim != 2 or not values.shape[1] or np.isinf(values).any():
        raise ValueError("Empty columns or infinite values are invalid")
    keep = ~np.isnan(values).all(axis=1)
    if not keep.all():
        warnings.warn(f"Bỏ qua {(~keep).sum()} dòng thiếu toàn bộ biến", RuntimeWarning)
    values = values[keep]
    if len(values) < 2 or np.isnan(values).all(axis=0).any():
        raise ValueError("Insufficient observations or an unidentifiable all-missing column")
    center = np.nanmean(values, axis=0)
    scale = np.nanstd(values, axis=0, ddof=0)
    scale[scale == 0] = 1.0
    standardized = (values - center) / scale
    em = _em_gaussian(standardized)
    d2 = 0.0
    for group in em["groups"]:
        observed = group["observed"]
        difference = group["sum"] / group["n"] - em["mean"][observed]
        inverse, _ = _inverse(em["covariance"][np.ix_(observed, observed)])
        d2 += group["n"] * float(difference @ inverse @ difference)
    df = int(sum(len(group["observed"]) for group in em["groups"]) - values.shape[1])
    p_value = float(chi2.sf(d2, df)) if df > 0 else np.nan
    if df <= 0:
        warnings.warn("df=0: không có tương phản pattern để kiểm định; p=NaN", RuntimeWarning)
    if not em["converged"] or em["singular_patterns"]:
        warnings.warn("Little MCAR không tin cậy: "
                      f"converged={em['converged']}; singular_patterns={em['singular_patterns']}; "
                      "không dùng kết quả để kết luận MCAR", RuntimeWarning)
    return (float(d2), df, p_value, em["converged"], em["n_iter"], em["singular_patterns"])


def vif_table(X):
    """Regression-based VIF with intercept; no implicit imputation/subsampling.

    Return numeric VIF/R² and an explicit display label for perfect or effectively
    perfect multicollinearity. The processed matrix for real VIF belongs to 4.6;
    NaN/inf inputs raise rather than silently deleting development observations.
    """
    if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
        raise ValueError("X must be a numeric DataFrame with unique columns")
    if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X):
        raise ValueError("VIF requires numeric columns")
    if len(X) < 2 or not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("VIF requires finite processed data; no implicit row removal or imputation")
    constants = [column for column in X if X[column].nunique() <= 1]
    usable = X.drop(columns=constants)
    matrix = np.column_stack([np.ones(len(X)), usable.to_numpy(dtype=float)])
    rows = []
    for index, column in enumerate(usable.columns, 1):
        with np.errstate(divide="ignore", invalid="ignore"):
            vif = float(variance_inflation_factor(matrix, index))
        r_squared = 1 - 1 / vif if np.isfinite(vif) else 1.0
        perfect = not np.isfinite(vif) or r_squared > 1 - 1e-10
        if perfect:
            vif, r_squared = np.inf, 1.0
        rows.append({"feature": column, "vif": vif, "r_squared": r_squared,
                     "vif_display": "inf (đa cộng tuyến hoàn hảo)" if perfect else f"{vif:.6g}"})
    result = pd.DataFrame(rows, columns=["feature", "vif", "r_squared", "vif_display"])
    result.attrs["dropped_constant_columns"] = constants
    result.attrs["n_observations"] = len(X)
    return result
