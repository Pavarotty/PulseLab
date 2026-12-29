"""General-purpose arbitrary function fitting engine and built-in physical models."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import gammaincc

from pulselab.analysis.histograms import detect_histogram_peaks
from pulselab.models.results import AverageWaveform, FitResult, HistogramResult

# ---------------------------------------------------------------------------
# Built-in physical models (every parameter has a clear, human-readable name)
# ---------------------------------------------------------------------------


def linear_model(x: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Linear model: y = slope * x + intercept."""
    return slope * x + intercept


def gaussian_model(x: np.ndarray, amplitude: float, mean: float, sigma: float) -> np.ndarray:
    """Unnormalized Gaussian peak: A * exp(-0.5 * ((x - mean) / sigma)^2)."""
    return amplitude * np.exp(-0.5 * ((x - mean) / sigma) ** 2)


def gaussian_plus_linear_model(
    x: np.ndarray,
    amplitude: float,
    mean: float,
    sigma: float,
    background_slope: float,
    background_intercept: float,
) -> np.ndarray:
    """Gaussian peak on top of a linear background (common for gamma photopeaks)."""
    return gaussian_model(x, amplitude, mean, sigma) + background_slope * x + background_intercept


def gaussian_plus_exponential_model(
    x: np.ndarray,
    amplitude: float,
    mean: float,
    sigma: float,
    bg_amplitude: float,
    bg_rate: float,
) -> np.ndarray:
    """Gaussian peak on top of an exponential background: A*G(x) + B*exp(-bg_rate * x).

    Using ``bg_rate`` (decay constant inverse) avoids singularities when the background is nearly flat
    (``bg_rate -> 0``) and supports both decaying (``bg_rate > 0``) and slightly rising backgrounds.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    exponent = np.clip(-bg_rate * x_arr, -500.0, 500.0)
    return gaussian_model(x_arr, amplitude, mean, sigma) + bg_amplitude * np.exp(exponent)


def evaluate_fit_background(
    fit_result: FitResult,
    x: np.ndarray | None = None,
) -> np.ndarray | None:
    """Evaluate only the background component of a peak+background ``FitResult``, or ``None`` if none."""
    x_eval = np.asarray(fit_result.x_curve if x is None else x, dtype=np.float64)
    params = fit_result.parameters
    if "background_slope" in params and "background_intercept" in params:
        return params["background_slope"] * x_eval + params["background_intercept"]
    if "bg_amplitude" in params and "bg_rate" in params:
        exponent = np.clip(-params["bg_rate"] * x_eval, -500.0, 500.0)
        return params["bg_amplitude"] * np.exp(exponent)
    return None


def compute_peak_significance(fit_result: FitResult) -> float | None:
    """Estimate peak signal significance (in sigma) from amplitude / amplitude uncertainty."""
    amp = fit_result.parameters.get("amplitude")
    amp_err = fit_result.uncertainties.get("amplitude")
    if amp is not None and amp_err is not None and np.isfinite(amp) and np.isfinite(amp_err) and amp_err > 0:
        return float(abs(amp) / amp_err)
    return None


def estimate_double_exponential_guess(
    x: np.ndarray,
    y: np.ndarray,
) -> list[dict[str, float]]:
    """Generate multi-start initial parameter candidates for ``double_exponential_decay_model``."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[finite], y_arr[finite]
    if len(x_arr) < 6:
        return [
            {
                "amplitude_fast": 0.5,
                "tau_fast": 1e-8,
                "amplitude_slow": 0.5,
                "tau_slow": 1e-7,
                "offset": 0.0,
            }
        ]

    order = np.argsort(x_arr)
    x_s, y_s = x_arr[order], y_arr[order]
    span = max(float(x_s[-1] - x_s[0]), 1e-12)
    x0 = float(x_s[0])
    tail_n = max(1, len(y_s) // 10)
    offset0 = float(np.median(y_s[-tail_n:]))
    y_amp = max(float(y_s[0] - offset0), float(np.max(y_s) - offset0), 1e-9)

    candidates: list[dict[str, float]] = []
    for f_fast, frac_fast, frac_slow in (
        (0.60, 0.06, 0.35),
        (0.45, 0.03, 0.25),
        (0.75, 0.12, 0.55),
        (0.30, 0.08, 0.70),
    ):
        tau_f = max(span * frac_fast, 1e-12)
        tau_s = max(span * frac_slow, tau_f * 2.0)
        # Compensate for x0 offset so A * exp(-x0 / tau) ~ f * y_amp
        exp_f = float(np.exp(np.clip(x0 / tau_f, -50.0, 50.0)))
        exp_s = float(np.exp(np.clip(x0 / tau_s, -50.0, 50.0)))
        candidates.append(
            {
                "amplitude_fast": float(f_fast * y_amp * exp_f),
                "tau_fast": tau_f,
                "amplitude_slow": float((1.0 - f_fast) * y_amp * exp_s),
                "tau_slow": tau_s,
                "offset": offset0,
            }
        )
    return candidates


def exponential_decay_model(
    x: np.ndarray,
    amplitude: float,
    tau: float,
    offset: float,
) -> np.ndarray:
    """Single exponential decay: A * exp(-x / tau) + offset."""
    return amplitude * np.exp(-x / tau) + offset


def double_exponential_decay_model(
    x: np.ndarray,
    amplitude_fast: float,
    tau_fast: float,
    amplitude_slow: float,
    tau_slow: float,
    offset: float,
) -> np.ndarray:
    """Double exponential decay (fast + slow scintillation components)."""
    return amplitude_fast * np.exp(-x / tau_fast) + amplitude_slow * np.exp(-x / tau_slow) + offset


def make_multi_gaussian_model(
    num_peaks: int,
    with_linear_background: bool = False,
) -> tuple[Callable[..., np.ndarray], tuple[str, ...]]:
    """Construct a sum-of-Gaussians callable with explicit human-readable parameter names."""
    if num_peaks < 1:
        raise ValueError(f"num_peaks must be >= 1, got {num_peaks}")

    param_names: list[str] = []
    for k in range(1, num_peaks + 1):
        param_names.extend([f"amp_{k}", f"mean_{k}", f"sigma_{k}"])
    if with_linear_background:
        param_names.extend(["background_slope", "background_intercept"])

    def multi_gaussian_fn(x: np.ndarray, *params: float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        total = np.zeros_like(x_arr, dtype=np.float64)
        for k in range(num_peaks):
            amp = params[3 * k]
            mean = params[3 * k + 1]
            sigma = params[3 * k + 2]
            total += gaussian_model(x_arr, amp, mean, sigma)
        if with_linear_background:
            slope, intercept = params[3 * num_peaks], params[3 * num_peaks + 1]
            total += slope * x_arr + intercept
        return total

    multi_gaussian_fn.__name__ = (
        f"multi_gaussian_{num_peaks}_peaks_linear_bg"
        if with_linear_background
        else f"multi_gaussian_{num_peaks}_peaks"
    )
    return multi_gaussian_fn, tuple(param_names)


# ---------------------------------------------------------------------------
# Arbitrary function fitting engine
# ---------------------------------------------------------------------------


def _infer_parameter_names(
    model_fn: Callable[..., np.ndarray],
    num_params: int,
    explicit_names: Sequence[str] | None = None,
) -> tuple[str, ...]:
    if explicit_names is not None:
        if len(explicit_names) != num_params:
            raise ValueError(
                f"Expected {num_params} parameter names, got {len(explicit_names)}."
            )
        return tuple(explicit_names)

    sig = inspect.signature(model_fn)
    params = list(sig.parameters.values())[1:]  # skip independent variable x
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if not has_varargs and len(params) == num_params:
        return tuple(p.name for p in params)
    return tuple(f"param_{idx + 1}" for idx in range(num_params))


def _resolve_initial_guess_and_bounds(
    model_fn: Callable[..., np.ndarray],
    initial_guess: Sequence[float] | Mapping[str, float],
    bounds: tuple[Sequence[float] | float, Sequence[float] | float]
    | Mapping[str, tuple[float, float]],
    parameter_names: Sequence[str] | None,
) -> tuple[tuple[str, ...], list[float], tuple[list[float], list[float]]]:
    if isinstance(initial_guess, Mapping):
        names = tuple(initial_guess.keys()) if parameter_names is None else tuple(parameter_names)
        p0 = [float(initial_guess[name]) for name in names]
    else:
        p0 = [float(val) for val in initial_guess]
        names = _infer_parameter_names(model_fn, len(p0), explicit_names=parameter_names)

    if isinstance(bounds, Mapping):
        lower = [float(bounds.get(name, (-np.inf, np.inf))[0]) for name in names]
        upper = [float(bounds.get(name, (-np.inf, np.inf))[1]) for name in names]
        resolved_bounds = (lower, upper)
    else:
        low_raw, high_raw = bounds
        lower = [float(low_raw)] * len(p0) if np.isscalar(low_raw) else [float(v) for v in low_raw]
        upper = [float(high_raw)] * len(p0) if np.isscalar(high_raw) else [float(v) for v in high_raw]
        resolved_bounds = (lower, upper)

    return names, p0, resolved_bounds


def fit_function(
    x: np.ndarray,
    y: np.ndarray,
    model_fn: Callable[..., np.ndarray],
    initial_guess: Sequence[float] | Mapping[str, float],
    sigma: np.ndarray | None = None,
    fit_range: tuple[float, float] | None = None,
    bounds: tuple[Sequence[float] | float, Sequence[float] | float]
    | Mapping[str, tuple[float, float]] = (-np.inf, np.inf),
    parameter_names: Sequence[str] | None = None,
    model_name: str | None = None,
    absolute_sigma: bool = True,
    maxfev: int = 20000,
    num_curve_points: int = 400,
) -> FitResult:
    """Fit any user-defined callable ``model_fn(x, *params)`` to 1D data.

    Args:
        x: 1D independent variable array.
        y: 1D dependent variable array.
        model_fn: Callable with signature ``f(x, p1, p2, ...)``.
        initial_guess: Sequence of floats or dict mapping parameter names to starting values.
        sigma: Optional 1D array of standard deviations on y. Points with sigma <= 0 are excluded.
        fit_range: Optional ``(x_min, x_max)`` slice to restrict the fit.
        bounds: Scipy-style ``(lower, upper)`` or dict ``{param_name: (low, high)}``.
        parameter_names: Optional explicit names (inferred automatically from ``model_fn`` signature).
        model_name: Optional human-readable label for plots and reports.
        absolute_sigma: Passed to ``scipy.optimize.curve_fit``.
        maxfev: Maximum function evaluations.
        num_curve_points: Number of evaluation points for smooth plotting curve.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError(f"x and y must be 1D arrays with identical shape, got {x_arr.shape} and {y_arr.shape}.")

    valid_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if fit_range is not None:
        valid_mask &= (x_arr >= fit_range[0]) & (x_arr <= fit_range[1])

    sigma_arr: np.ndarray | None = None
    if sigma is not None:
        sigma_arr = np.asarray(sigma, dtype=np.float64)
        if sigma_arr.shape != x_arr.shape:
            raise ValueError(f"sigma shape {sigma_arr.shape} must match x shape {x_arr.shape}.")
        valid_mask &= np.isfinite(sigma_arr) & (sigma_arr > 0)

    x_fit = x_arr[valid_mask]
    y_fit = y_arr[valid_mask]
    sigma_fit = sigma_arr[valid_mask] if sigma_arr is not None else None

    names, p0, resolved_bounds = _resolve_initial_guess_and_bounds(
        model_fn, initial_guess, bounds, parameter_names
    )

    if len(x_fit) <= len(p0):
        raise ValueError(
            f"Not enough valid points ({len(x_fit)}) to fit {len(p0)} parameters."
        )

    # Normalize parameters to O(1) so finite-difference Jacobians and trust regions
    # remain accurate when physical quantities span tiny/huge scales (e.g. V*s ~ 1e-10).
    lower_bounds, upper_bounds = resolved_bounds
    scales = np.ones(len(p0), dtype=np.float64)
    for idx, val in enumerate(p0):
        lo_i, hi_i = lower_bounds[idx], upper_bounds[idx]
        if np.isfinite(val) and val != 0.0:
            scales[idx] = abs(val)
        elif np.isfinite(lo_i) and np.isfinite(hi_i) and hi_i > lo_i:
            scales[idx] = max(abs(lo_i), abs(hi_i), hi_i - lo_i)
        elif np.isfinite(lo_i) and lo_i != 0.0:
            scales[idx] = abs(lo_i)
        elif np.isfinite(hi_i) and hi_i != 0.0:
            scales[idx] = abs(hi_i)

    u0 = np.asarray(p0, dtype=np.float64) / scales
    u_bounds = (
        np.asarray(lower_bounds, dtype=np.float64) / scales,
        np.asarray(upper_bounds, dtype=np.float64) / scales,
    )

    def _scaled_model(xv: np.ndarray, *u_params: float) -> np.ndarray:
        raw_params = np.asarray(u_params, dtype=np.float64) * scales
        return model_fn(xv, *raw_params)

    uopt, ucov = curve_fit(
        _scaled_model,
        x_fit,
        y_fit,
        p0=u0,
        sigma=sigma_fit,
        absolute_sigma=absolute_sigma if sigma_fit is not None else False,
        bounds=u_bounds,
        maxfev=maxfev,
    )
    popt = uopt * scales
    pcov = np.outer(scales, scales) * ucov

    diag = np.diag(pcov)
    perr = np.where(np.isfinite(diag) & (diag >= 0), np.sqrt(np.maximum(diag, 0.0)), np.nan)

    y_pred = np.asarray(model_fn(x_fit, *popt), dtype=np.float64)
    residuals = y_fit - y_pred

    ndf = max(len(x_fit) - len(popt), 1)
    if sigma_fit is not None:
        chi2: float | None = float(np.sum((residuals / sigma_fit) ** 2))
        reduced_chi2: float | None = chi2 / ndf
        p_value: float | None = float(gammaincc(0.5 * ndf, 0.5 * chi2)) if (np.isfinite(chi2) and chi2 >= 0.0) else None
    else:
        chi2 = None
        reduced_chi2 = None
        p_value = None

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    resolved_range = (
        (float(fit_range[0]), float(fit_range[1]))
        if fit_range is not None
        else (float(np.min(x_fit)), float(np.max(x_fit)))
    )
    x_curve = np.linspace(resolved_range[0], resolved_range[1], num_curve_points)
    y_curve = np.asarray(model_fn(x_curve, *popt), dtype=np.float64)

    resolved_model_name = model_name or getattr(model_fn, "__name__", "custom_model")

    return FitResult(
        model_name=resolved_model_name,
        parameter_names=names,
        parameters={name: float(val) for name, val in zip(names, popt)},
        uncertainties={name: float(err) for name, err in zip(names, perr)},
        covariance=pcov.astype(np.float64),
        x_fit=x_fit,
        y_fit=y_fit,
        y_predicted=y_pred,
        residuals=residuals,
        x_curve=x_curve,
        y_curve=y_curve,
        chi2=chi2,
        ndf=ndf,
        reduced_chi2=reduced_chi2,
        r_squared=r_squared,
        fit_range=resolved_range,
        p_value=p_value,
        callable_model=model_fn,
    )


def fit_histogram(
    histogram: HistogramResult,
    model_fn: Callable[..., np.ndarray],
    initial_guess: Sequence[float] | Mapping[str, float],
    fit_range: tuple[float, float] | None = None,
    use_poisson_errors: bool = True,
    ignore_empty_bins: bool = True,
    bounds: tuple[Sequence[float] | float, Sequence[float] | float]
    | Mapping[str, tuple[float, float]] = (-np.inf, np.inf),
    parameter_names: Sequence[str] | None = None,
    model_name: str | None = None,
    maxfev: int = 20000,
) -> FitResult:
    """Fit any arbitrary callable to a HistogramResult."""
    x = histogram.bin_centers
    y = histogram.counts
    sigma: np.ndarray | None = None
    if use_poisson_errors:
        sigma = histogram.uncertainties.copy()
        if not ignore_empty_bins:
            sigma = np.where(sigma > 0, sigma, 1.0)
    elif ignore_empty_bins:
        # Exclude empty bins via a temporary finite mask on y
        y = np.where(y > 0, y, np.nan)

    return fit_function(
        x=x,
        y=y,
        model_fn=model_fn,
        initial_guess=initial_guess,
        sigma=sigma,
        fit_range=fit_range,
        bounds=bounds,
        parameter_names=parameter_names,
        model_name=model_name,
        maxfev=maxfev,
    )


def fit_average_waveform(
    average_waveform: AverageWaveform,
    model_fn: Callable[..., np.ndarray],
    initial_guess: Sequence[float] | Mapping[str, float],
    fit_range: tuple[float, float] | None = None,
    use_sem_errors: bool = True,
    bounds: tuple[Sequence[float] | float, Sequence[float] | float]
    | Mapping[str, tuple[float, float]] = (-np.inf, np.inf),
    parameter_names: Sequence[str] | None = None,
    model_name: str | None = None,
    *,
    start_after_peak_s: float | None = None,
    start_after_peak_samples: int | None = None,
    polarity: str = "positive",
) -> FitResult:
    """Fit any arbitrary callable (e.g. exponential decay) to an AverageWaveform.

    Optionally set ``start_after_peak_s`` or ``start_after_peak_samples`` to automatically anchor
    the start of the fit window relative to each waveform's peak (ideal for batch tail-decay fits
    across runs with differing durations or trigger offsets).
    """
    t_axis = np.asarray(average_waveform.time_axis_s, dtype=np.float64)
    y_mean = np.asarray(average_waveform.mean_voltage_v, dtype=np.float64)
    sigma = average_waveform.sem_voltage_v if use_sem_errors and np.any(average_waveform.sem_voltage_v > 0) else None

    effective_range = fit_range
    if (start_after_peak_s is not None or start_after_peak_samples is not None) and len(t_axis) > 1:
        sig = -y_mean if polarity == "negative" else y_mean
        peak_idx = int(np.argmax(sig))
        if start_after_peak_samples is not None:
            start_idx = min(len(t_axis) - 1, max(0, peak_idx + int(start_after_peak_samples)))
            t_start = float(t_axis[start_idx])
        else:
            t_start = float(t_axis[peak_idx]) + float(start_after_peak_s or 0.0)
        t_stop = float(fit_range[1]) if (fit_range is not None and fit_range[1] is not None) else float(t_axis[-1])
        effective_range = (t_start, t_stop)

    return fit_function(
        x=t_axis,
        y=y_mean,
        model_fn=model_fn,
        initial_guess=initial_guess,
        sigma=sigma,
        fit_range=effective_range,
        bounds=bounds,
        parameter_names=parameter_names,
        model_name=model_name,
    )


def fit_gaussian_peak(
    histogram: HistogramResult,
    fit_range: tuple[float, float] | None = None,
    with_linear_background: bool = False,
    with_exponential_background: bool = False,
    use_poisson_errors: bool = True,
) -> FitResult:
    """Fit a single Gaussian peak (optionally with linear or exponential background) with auto guesses."""
    x = histogram.bin_centers
    y = histogram.counts
    mask = np.ones_like(x, dtype=bool)
    if fit_range is not None:
        mask = (x >= fit_range[0]) & (x <= fit_range[1])

    x_sub = x[mask]
    y_sub = y[mask]
    if len(x_sub) < 4:
        raise ValueError("Fit range contains fewer than 4 histogram bins.")

    peak_idx = int(np.argmax(y_sub))
    amp_guess = float(max(y_sub[peak_idx], 1.0))
    mean_guess = float(x_sub[peak_idx])
    weights = np.maximum(y_sub, 0.0)
    if np.sum(weights) > 0:
        var = float(np.average((x_sub - mean_guess) ** 2, weights=weights))
        sigma_guess = max(float(np.sqrt(var)) * 0.5, histogram.bin_width)
    else:
        sigma_guess = max((float(x_sub[-1] - x_sub[0])) / 6.0, histogram.bin_width)

    if with_exponential_background:
        span = max(float(x_sub[-1] - x_sub[0]), histogram.bin_width)
        y_lo = max(float(np.median(y_sub[: max(1, len(y_sub) // 6)])), 0.1)
        y_hi = max(float(np.median(y_sub[-max(1, len(y_sub) // 6) :])), 0.1)
        rate_guess = float(np.clip(np.log(y_lo / y_hi) / span, -5.0 / span, 10.0 / span))
        bg_amp_guess = max(float(y_lo * np.exp(np.clip(rate_guess * float(x_sub[0]), -30.0, 30.0))), 1e-6)
        peak_bg_est = float(bg_amp_guess * np.exp(np.clip(-rate_guess * mean_guess, -30.0, 30.0)))
        initial_guess = {
            "amplitude": max(amp_guess - min(peak_bg_est, 0.8 * amp_guess), 1.0),
            "mean": mean_guess,
            "sigma": sigma_guess,
            "bg_amplitude": bg_amp_guess,
            "bg_rate": rate_guess,
        }
        bounds = {
            "amplitude": (0.0, np.inf),
            "mean": (float(x_sub[0]), float(x_sub[-1])),
            "sigma": (histogram.bin_width * 0.2, float(x_sub[-1] - x_sub[0])),
            "bg_amplitude": (0.0, np.inf),
            "bg_rate": (-20.0 / span, 50.0 / span),
        }
        return fit_histogram(
            histogram,
            model_fn=gaussian_plus_exponential_model,
            initial_guess=initial_guess,
            fit_range=fit_range,
            use_poisson_errors=use_poisson_errors,
            bounds=bounds,
            model_name="gaussian_plus_exponential",
        )

    if with_linear_background:
        bg_intercept_guess = float(min(y_sub[0], y_sub[-1]))
        initial_guess = {
            "amplitude": max(amp_guess - bg_intercept_guess, 1.0),
            "mean": mean_guess,
            "sigma": sigma_guess,
            "background_slope": 0.0,
            "background_intercept": bg_intercept_guess,
        }
        bounds = {
            "amplitude": (0.0, np.inf),
            "mean": (float(x_sub[0]), float(x_sub[-1])),
            "sigma": (histogram.bin_width * 0.2, float(x_sub[-1] - x_sub[0])),
            "background_slope": (-np.inf, np.inf),
            "background_intercept": (-np.inf, np.inf),
        }
        return fit_histogram(
            histogram,
            model_fn=gaussian_plus_linear_model,
            initial_guess=initial_guess,
            fit_range=fit_range,
            use_poisson_errors=use_poisson_errors,
            bounds=bounds,
            model_name="gaussian_plus_linear",
        )

    initial_guess = {
        "amplitude": amp_guess,
        "mean": mean_guess,
        "sigma": sigma_guess,
    }
    bounds = {
        "amplitude": (0.0, np.inf),
        "mean": (float(x_sub[0]), float(x_sub[-1])),
        "sigma": (histogram.bin_width * 0.2, float(x_sub[-1] - x_sub[0])),
    }
    return fit_histogram(
        histogram,
        model_fn=gaussian_model,
        initial_guess=initial_guess,
        fit_range=fit_range,
        use_poisson_errors=use_poisson_errors,
        bounds=bounds,
        model_name="gaussian",
    )


def fit_multi_gaussian_peaks(
    histogram: HistogramResult,
    peak_centers: Sequence[float] | None = None,
    num_peaks: int | None = None,
    fit_range: tuple[float, float] | None = None,
    prominence: float | None = None,
    distance_bins: int = 3,
    with_linear_background: bool = False,
    use_poisson_errors: bool = True,
) -> FitResult:
    """Fit multiple Gaussian peaks simultaneously (ideal for SiPM single-cell finger spectra)."""
    if peak_centers is None:
        if fit_range is not None:
            lo_r, hi_r = sorted((float(fit_range[0]), float(fit_range[1])))
            in_rng = np.flatnonzero((histogram.bin_centers >= lo_r) & (histogram.bin_centers <= hi_r))
            if len(in_rng) < 3:
                raise ValueError("Fit range contains fewer than 3 histogram bins.")
            i0, i1 = int(in_rng[0]), int(in_rng[-1]) + 1
            search_hist = HistogramResult(
                run_name=histogram.run_name,
                variable_name=histogram.variable_name,
                unit=histogram.unit,
                bin_edges=histogram.bin_edges[i0 : i1 + 1],
                bin_centers=histogram.bin_centers[i0:i1],
                counts=histogram.counts[i0:i1],
                uncertainties=histogram.uncertainties[i0:i1],
                num_entries=int(np.sum(histogram.counts[i0:i1])),
                underflow=histogram.underflow,
                overflow=histogram.overflow,
                is_density=histogram.is_density,
            )
        else:
            search_hist = histogram

        detected = detect_histogram_peaks(
            search_hist,
            prominence=prominence,
            distance_bins=distance_bins,
            max_peaks=num_peaks,
        )
        if len(detected) == 0:
            raise ValueError(
                "No peaks were detected automatically. Pass explicit 'peak_centers' or lower 'prominence'."
            )
        centers = sorted(float(c) for c in detected["center"].to_list())
    else:
        centers = sorted(float(c) for c in peak_centers)

    n_peaks = len(centers)
    model_fn, param_names = make_multi_gaussian_model(
        n_peaks, with_linear_background=with_linear_background
    )

    if n_peaks > 1:
        typical_spacing = float(np.median(np.diff(centers)))
    else:
        typical_spacing = float(histogram.bin_edges[-1] - histogram.bin_edges[0]) / 4.0
    sigma_guess = max(typical_spacing * 0.22, histogram.bin_width)

    p0: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    half_search = max(typical_spacing * 0.45, histogram.bin_width * 2.0)

    for center in centers:
        nearest_idx = int(np.argmin(np.abs(histogram.bin_centers - center)))
        amp_guess = float(max(histogram.counts[nearest_idx], 1.0))
        p0.extend([amp_guess, center, sigma_guess])
        lower.extend([0.0, center - half_search, histogram.bin_width * 0.2])
        upper.extend([np.inf, center + half_search, typical_spacing * 1.2])

    if with_linear_background:
        p0.extend([0.0, 0.0])
        lower.extend([-np.inf, -np.inf])
        upper.extend([np.inf, np.inf])

    return fit_histogram(
        histogram,
        model_fn=model_fn,
        initial_guess=p0,
        fit_range=fit_range,
        use_poisson_errors=use_poisson_errors,
        bounds=(lower, upper),
        parameter_names=param_names,
        model_name=model_fn.__name__,
    )
