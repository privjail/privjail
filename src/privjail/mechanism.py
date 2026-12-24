# Copyright 2025 TOYOTA MOTOR CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import TypeVar, Sequence, Any
import math

import numpy as _np
import pandas as _pd
import egrpc

from numbers import Real

from .util import DPError, floating, realnum
from .accountants import BudgetType, PureDPAccountant, ApproxDPAccountant, zCDPAccountant, RDPAccountant, RDPBudgetType, RDPSubsamplingAccountant, DummyAccountant, ParallelAccountant, get_lsca_of_same_family
# These formula helpers support explicit value+sensitivity+accountant
# entrypoints used by aggregate reveal after the private-term wrappers were
# removed.
from .accountants import Accountant
from .numpy.aggregate import PrivAggNDArray
from .pandas.aggregate import (
    AggBound,
    PrivAggDataFrame,
    PrivAggSeries,
    aggScalarDyadic,
    aggScalarFloat64,
    aggScalarNat,
)
from .scalar import PrivFloat, PrivInt

T = TypeVar("T")


@egrpc.function
def _reveal_priv_int(x: PrivInt, *, eps: float | None = None) -> float:
    return laplace_mechanism(
        x._value,
        sensitivity=float(x._bound),
        accountant=x.accountant,
        eps=eps,
    )


@egrpc.function
def _reveal_priv_float(x: PrivFloat, *, eps: float | None = None) -> float:
    return laplace_mechanism(
        x._valueInt / (2 ** x._k),
        sensitivity=float(x._boundInt / (2 ** x._k)),
        accountant=x.accountant,
        eps=eps,
    )


def _reveal_dyadic_lattice(
    value: _np.ndarray[Any, Any],
    *,
    k: int,
    scale: float,
) -> _np.ndarray[Any, Any]:
    if k < 0:
        raise RuntimeError("dyadic aggregate scale must be nonnegative")
    factor = math.ldexp(1.0, k)
    sigma_int = float(scale) * factor
    if sigma_int <= 0.0 or not math.isfinite(sigma_int):
        raise ValueError("dyadic Gaussian reveal scale is outside the integer lattice budget")
    scaled = _np.asarray(value, dtype=_np.float64) * factor
    lattice = _np.rint(scaled)
    # This is an invariant tripwire, not an ordinary verified egrpc error:
    # dyadic aggregate values should be exact descales of int64 witnesses.
    _np.testing.assert_array_equal(scaled, lattice)
    limit = float(_np.iinfo(_np.int64).max)
    if bool(_np.any(_np.abs(lattice) > limit)):
        raise RuntimeError("dyadic aggregate value is outside int64 lattice range")
    noisy_lattice = _np.rint(
        _np.random.normal(loc=lattice, scale=sigma_int, size=lattice.shape)
    )
    return _np.asarray(noisy_lattice * math.ldexp(1.0, -k))


@egrpc.function
def _reveal_priv_agg_series(
    agg: PrivAggSeries,
    *,
    eps: float | None = None,
    delta: float | None = None,
    rho: float | None = None,
    scale: float | None = None,
    mech: str = "laplace",
) -> _pd.Series:
    return reveal_aggregate_value(
        agg._value,
        agg.bound,
        agg.accountant,
        eps=eps,
        delta=delta,
        rho=rho,
        scale=scale,
        mech=mech,
    )


@egrpc.function
def _reveal_priv_agg_dataframe(
    agg: PrivAggDataFrame,
    *,
    eps: float | None = None,
    delta: float | None = None,
    rho: float | None = None,
    scale: float | None = None,
    mech: str = "laplace",
) -> _pd.DataFrame:
    return reveal_aggregate_value(
        agg._value,
        agg.bound,
        agg.accountant,
        eps=eps,
        delta=delta,
        rho=rho,
        scale=scale,
        mech=mech,
    )


@egrpc.function
def _reveal_priv_agg_ndarray(
    agg: PrivAggNDArray,
    *,
    eps: float | None = None,
    delta: float | None = None,
    rho: float | None = None,
    mech: str = "gaussian",
    scale: float | None = None,
) -> _np.ndarray[Any, Any]:
    if mech == "laplace":
        return reveal_aggregate_value(
            agg._value,
            agg.bound,
            agg.accountant,
            eps=eps,
            scale=scale,
            mech=mech,
        )

    if mech != "gaussian":
        raise ValueError(f"Unknown DP mechanism: '{mech}'")

    payload = gaussian_agg_bound_payload(agg.bound)
    sensitivity = agg_scalar_value(payload)
    budget, resolved_scale = resolve_gaussian_budget(
        sensitivity,
        agg.accountant,
        eps=eps,
        delta=delta,
        rho=rho,
        scale=scale,
    )
    if isinstance(payload, aggScalarDyadic) and _np.issubdtype(agg._value.dtype, _np.floating):
        out = _reveal_dyadic_lattice(agg._value, k=int(payload.k), scale=float(resolved_scale))
    else:
        out = _np.asarray(_np.random.normal(loc=agg._value, scale=resolved_scale, size=agg._value.shape))
    agg.accountant.spend(budget)  # type: ignore[arg-type]
    return out


# Budget validation and calibration formula helpers.
def assert_sensitivity(sensitivity: realnum) -> None:
    if not math.isfinite(float(sensitivity)):
        raise DPError("Unbounded sensitivity")

    if sensitivity <= 0:
        raise DPError(f"Invalid sensitivity ({sensitivity})")

def assert_eps(eps: floating) -> None:
    if eps <= 0:
        raise DPError(f"Invalid epsilon ({eps})")

def assert_delta(delta: floating) -> None:
    if not math.isfinite(float(delta)) or delta <= 0 or 1.0 < delta:
        raise DPError(f"Invalid delta ({delta})")

def assert_approx_gaussian_eps(eps: floating) -> None:
    if not math.isfinite(float(eps)) or eps <= 0 or eps >= 1.0:
        raise DPError(
            f"Classical approximate Gaussian calibration requires epsilon in (0, 1) ({eps})"
        )

def assert_approx_gaussian_delta(delta: floating) -> None:
    if not math.isfinite(float(delta)) or delta <= 0 or delta >= 1.0:
        raise DPError(
            f"Classical approximate Gaussian calibration requires delta in (0, 1) ({delta})"
        )

def assert_approx_gaussian_scale(scale: floating) -> None:
    if not math.isfinite(float(scale)) or scale <= 0:
        raise DPError(
            f"Classical approximate Gaussian calibration requires finite scale > 0 ({scale})"
        )

def assert_rho(rho: floating) -> None:
    if rho <= 0:
        raise DPError(f"Invalid rho ({rho})")

def assert_laplace_scale(scale: floating) -> None:
    if scale <= 0:
        raise DPError(f"Invalid scale ({scale})")

def assert_gaussian_scale(scale: floating) -> None:
    if scale <= 0:
        raise DPError(f"Invalid scale ({scale})")

def resolve_laplace_params(sensitivity : float,
                           *,
                           eps         : float | None = None,
                           scale       : float | None = None,
                           ) -> tuple[float, float]:
    if eps is None and scale is None:
        raise ValueError("Either eps or scale must be specified.")

    elif eps is not None and scale is not None:
        raise ValueError("eps and scale cannot be specified simultaneously.")

    elif eps is not None:
        assert_eps(eps)
        resolved_scale = sensitivity / eps
        assert_laplace_scale(resolved_scale)
        return eps, resolved_scale

    elif scale is not None:
        assert_laplace_scale(scale)
        resolved_eps = sensitivity / scale
        assert_eps(resolved_eps)
        return resolved_eps, scale

    else:
        raise Exception

def classical_gaussian_coefficient(delta: float) -> float:
    # The Algorithmic Foundations of Differential Privacy
    # https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf
    # Theorem 3.22 assumes epsilon in (0, 1) and delta in (0, 1), and uses
    # c² > 2 log(1.25 / delta).  Move upward until the strict floating-point
    # inequality holds; rounding downward would under-calibrate sigma.
    assert_approx_gaussian_delta(delta)
    # Bias each floating operation outward before selecting c.  The final
    # loop still checks the strict theorem premise in floating arithmetic.
    log_ratio_upper = math.nextafter(
        math.nextafter(math.log(1.25), math.inf)
        - math.nextafter(math.log(delta), -math.inf),
        math.inf,
    )
    threshold = math.nextafter(2.0 * log_ratio_upper, math.inf)
    coefficient = math.sqrt(threshold)
    while coefficient * coefficient <= threshold:
        coefficient = math.nextafter(coefficient, math.inf)
    return coefficient

def sigma_from_eps_delta(sensitivity: float, eps: float, delta: float) -> float:
    assert_sensitivity(sensitivity)
    assert_approx_gaussian_eps(eps)
    numerator = math.nextafter(
        sensitivity * classical_gaussian_coefficient(delta), math.inf
    )
    return math.nextafter(numerator / eps, math.inf)

def eps_from_sigma_delta(sensitivity: float, sigma: float, delta: float) -> float:
    assert_sensitivity(sensitivity)
    assert_approx_gaussian_scale(sigma)
    numerator = math.nextafter(
        sensitivity * classical_gaussian_coefficient(delta), math.inf
    )
    resolved_eps = math.nextafter(numerator / sigma, math.inf)
    assert_approx_gaussian_eps(resolved_eps)
    return resolved_eps

def sigma_from_rho(sensitivity: float, rho: float) -> float:
    # Concentrated Differential Privacy: Simplifications, Extensions, and Lower Bounds
    # https://arxiv.org/pdf/1605.02065
    # Proposition 1.6
    return sensitivity / math.sqrt(2.0 * rho)

def rho_from_sigma(sensitivity: float, sigma: float) -> float:
    return sensitivity * sensitivity / (2.0 * sigma * sigma)

def rdp_eps_from_sigma(sensitivity: float, sigma: float, alpha: float) -> float:
    # Rényi Differential Privacy
    # https://arxiv.org/pdf/1702.07476
    # Example 1: Gaussian mechanism satisfies (α, αΔ²/(2σ²))-RDP
    return alpha * sensitivity * sensitivity / (2.0 * sigma * sigma)

def subsampled_rdp_eps_from_sigma(sensitivity   : float,
                                  sigma         : float,
                                  alpha         : float,
                                  sampling_rate : float,
                                  ) -> float:
    if sampling_rate <= 0 or sampling_rate > 1:
        raise ValueError("sampling_rate must be in (0, 1]")

    if not float(alpha).is_integer() or alpha < 2:
        raise ValueError("alpha must be an integer >= 2 for subsampled RDP")

    if sampling_rate == 1.0:
        return rdp_eps_from_sigma(sensitivity, sigma, alpha)

    # Rényi Differential Privacy of the Sampled Gaussian Mechanism
    # https://arxiv.org/abs/1908.10530
    # Theorem 9: A_α = Σ_{k=0}^{α} C(α,k) (1-q)^{α-k} q^k exp((k²-k) Δ²/(2σ²))
    # ε(α) = log(A_α) / (α-1)
    alpha_int = int(alpha)
    q = sampling_rate
    c = (sensitivity ** 2) / (2.0 * sigma ** 2)

    k = _np.arange(alpha_int + 1, dtype=float)
    log_binom = _np.array([math.lgamma(alpha_int + 1) - math.lgamma(ki + 1) - math.lgamma(alpha_int - ki + 1) for ki in k])
    log_terms = log_binom + (alpha_int - k) * _np.log(1 - q) + k * _np.log(q) + (k * k - k) * c
    log_a = float(_np.logaddexp.reduce(log_terms))

    return log_a / (alpha - 1)

def resolve_gaussian_params_approx(sensitivity : float,
                                   *,
                                   eps         : float | None = None,
                                   delta       : float | None = None,
                                   scale       : float | None = None,
                                   ) -> tuple[float, float]:
    if delta is None:
        raise ValueError("delta must be specified when using the Gaussian mechanism under approx DP.")

    assert_approx_gaussian_delta(delta)

    if eps is None and scale is None:
        raise ValueError("Either eps or scale must be specified.")

    elif eps is not None and scale is not None:
        raise ValueError("eps and scale cannot be specified simultaneously.")

    elif eps is not None:
        assert_approx_gaussian_eps(eps)
        resolved_scale = sigma_from_eps_delta(sensitivity, eps, delta)
        assert_approx_gaussian_scale(resolved_scale)
        return eps, resolved_scale

    elif scale is not None:
        assert_approx_gaussian_scale(scale)
        resolved_eps = eps_from_sigma_delta(sensitivity, scale, delta)
        assert_eps(resolved_eps)
        return resolved_eps, scale

    else:
        raise Exception

def resolve_gaussian_params_zcdp(sensitivity : float,
                                 *,
                                 rho         : float | None = None,
                                 scale       : float | None = None,
                                 ) -> tuple[float, float]:
    if rho is None and scale is None:
        raise ValueError("Either rho or scale must be specified.")

    elif rho is not None and scale is not None:
        raise ValueError("rho and scale cannot be specified simultaneously.")

    elif rho is not None:
        assert_rho(rho)
        resolved_scale = sigma_from_rho(sensitivity, rho)
        assert_gaussian_scale(resolved_scale)
        return rho, resolved_scale

    elif scale is not None:
        assert_gaussian_scale(scale)
        resolved_rho = rho_from_sigma(sensitivity, scale)
        assert_rho(resolved_rho)
        return resolved_rho, scale

    else:
        raise Exception

def resolve_gaussian_params_rdp(sensitivity   : float,
                                alpha         : list[float],
                                *,
                                scale         : float | None = None,
                                sampling_rate : float | None = None,
                                ) -> tuple[RDPBudgetType, float]:
    if scale is None:
        raise ValueError("scale must be specified when using the Gaussian mechanism under RDP.")

    assert_gaussian_scale(scale)

    if sampling_rate is None:
        budget = {a: rdp_eps_from_sigma(sensitivity, scale, a) for a in alpha}
    else:
        budget = {a: subsampled_rdp_eps_from_sigma(sensitivity, scale, a, sampling_rate) for a in alpha}

    return budget, scale


# The functions below use explicit value+sensitivity+accountant entrypoints
# for private scalar/aggregate reveal and public mechanism APIs. Their branch
# structure supports scalar, Series, DataFrame, and NDArray inputs, while
# sensitivity comes from verified aggregate metadata rather than a distance
# object.
def agg_scalar_value(value: aggScalarNat | aggScalarFloat64 | aggScalarDyadic) -> float:
    if isinstance(value, aggScalarNat):
        return float(value.n)
    if isinstance(value, aggScalarDyadic):
        return float(value.n) * (2.0 ** (-int(value.k)))
    return float(value.b)


def agg_bound_payload(bound: Sequence[AggBound]) -> aggScalarNat | aggScalarFloat64 | aggScalarDyadic:
    # Compatibility helper for older internal imports.  Mechanism-specific
    # reveal paths must use the Laplace/Gaussian selectors below.
    if not bound:
        raise ValueError("aggregate reveal requires a bound entry")
    b = bound[0]
    for component in (b.l2, b.l1, b.linf, b.l0):
        payload = getattr(component, "payload", None)
        if payload is not None:
            return payload
    raise ValueError("aggregate reveal requires a finite sensitivity bound")


def laplace_agg_bound_payload(bound: Sequence[AggBound]) -> aggScalarNat | aggScalarFloat64 | aggScalarDyadic:
    if not bound:
        raise ValueError("aggregate reveal requires a bound entry")
    payload = getattr(bound[0].l1, "payload", None)
    if payload is None:
        raise ValueError("Laplace aggregate reveal requires an L1 sensitivity bound")
    return payload


def gaussian_agg_bound_payload(bound: Sequence[AggBound]) -> aggScalarNat | aggScalarFloat64 | aggScalarDyadic:
    if not bound:
        raise ValueError("aggregate reveal requires a bound entry")
    b = bound[0]
    for component in (b.l2, b.l1):
        payload = getattr(component, "payload", None)
        if payload is not None:
            return payload
    raise ValueError("Gaussian aggregate reveal requires an L2 or L1 sensitivity bound")


def agg_bound_sensitivity(bound: Sequence[AggBound]) -> float:
    # Compatibility helper; do not use for mechanism-specific bound choice.
    return agg_scalar_value(agg_bound_payload(bound))


def agg_bound_sensitivities(bound: Sequence[AggBound]) -> list[float]:
    # Compatibility helper; do not use for mechanism-specific bound choice.
    if not bound:
        raise ValueError("aggregate reveal requires a bound entry")
    return [agg_scalar_value(agg_bound_payload([component])) for component in bound]


def laplace_agg_bound_sensitivities(bound: Sequence[AggBound]) -> list[float]:
    if not bound:
        raise ValueError("aggregate reveal requires a bound entry")
    return [agg_scalar_value(laplace_agg_bound_payload([component])) for component in bound]


def gaussian_agg_bound_sensitivities(bound: Sequence[AggBound]) -> list[float]:
    if not bound:
        raise ValueError("aggregate reveal requires a bound entry")
    return [agg_scalar_value(gaussian_agg_bound_payload([component])) for component in bound]


# Laplace mechanism budget branches.
def resolve_laplace_budget(
    sensitivity: float | Sequence[float],
    accountant: Accountant[Any],
    *,
    eps: float | None = None,
    scale: float | None = None,
) -> tuple[BudgetType, float | list[float]]:
    if not isinstance(sensitivity, Real):
        # Legacy partitioned Series/DataFrame branches read
        # `prisoner._partitioned_distances`; aggregate reveal receives the
        # verified per-component sensitivity vector directly.
        sensitivities = [float(s) for s in sensitivity]
        if len(sensitivities) == 0:
            raise ValueError("partitioned sensitivity must not be empty")
        for item in sensitivities:
            assert_sensitivity(item)

        if eps is None and scale is None:
            raise ValueError("Either eps or scale must be specified.")
        if eps is not None and scale is not None:
            raise ValueError("eps and scale cannot be specified simultaneously.")
        if eps is not None:
            assert_eps(eps)
            # Split the privacy budget over the explicit sensitivity vector
            # length, the object-model replacement for the copied branch's
            # partitioned distance list.
            eps_each = eps / len(sensitivities)
            resolved_scale = [
                resolve_laplace_params(item, eps=eps_each)[1]
                for item in sensitivities
            ]
            resolved_eps = eps
        else:
            assert scale is not None
            assert_laplace_scale(scale)
            resolved_eps = sum(
                resolve_laplace_params(item, scale=scale)[0]
                for item in sensitivities
            )
            resolved_scale = scale

        if isinstance(accountant, PureDPAccountant):
            return resolved_eps, resolved_scale
        if isinstance(accountant, ApproxDPAccountant):
            return (resolved_eps, 0.0), resolved_scale
        raise RuntimeError("Laplace mechanism requires a Pure or Approx DP accountant")

    assert_sensitivity(float(sensitivity))
    resolved_eps, resolved_scale = resolve_laplace_params(
        float(sensitivity),
        eps=eps,
        scale=scale,
    )

    if isinstance(accountant, PureDPAccountant):
        return resolved_eps, resolved_scale
    if isinstance(accountant, ApproxDPAccountant):
        return (resolved_eps, 0.0), resolved_scale
    raise RuntimeError("Laplace mechanism requires a Pure or Approx DP accountant")


# Gaussian mechanism budget branches.
def resolve_gaussian_budget(
    sensitivity: float | Sequence[float],
    accountant: Accountant[Any],
    *,
    eps: float | None = None,
    delta: float | None = None,
    rho: float | None = None,
    scale: float | None = None,
) -> tuple[BudgetType, float | list[float]]:
    if not isinstance(sensitivity, Real):
        # Partitioned aggregate release receives one verified sensitivity per
        # output component.
        sensitivities = [float(s) for s in sensitivity]
        if len(sensitivities) == 0:
            raise ValueError("partitioned sensitivity must not be empty")
        for item in sensitivities:
            assert_sensitivity(item)

        if isinstance(accountant, PureDPAccountant):
            raise DPError("Gaussian mechanism cannot be used under Pure DP")

        if isinstance(accountant, ApproxDPAccountant):
            if delta is None:
                raise ValueError(
                    "delta must be specified when using the Gaussian mechanism under approx DP."
                )
            assert_approx_gaussian_delta(delta)
            # Split the requested budget evenly across output components.
            delta_each = delta / len(sensitivities)
            if eps is not None and scale is not None:
                raise ValueError("eps and scale cannot be specified simultaneously.")
            if eps is not None:
                assert_eps(eps)
                # Calibrate each component against its share of epsilon.
                eps_each = eps / len(sensitivities)
                resolved_scale = [
                    resolve_gaussian_params_approx(
                        item,
                        eps=eps_each,
                        delta=delta_each,
                    )[1]
                    for item in sensitivities
                ]
                resolved_eps = eps
            elif scale is not None:
                assert_gaussian_scale(scale)
                resolved_eps = sum(
                    resolve_gaussian_params_approx(
                        item,
                        delta=delta_each,
                        scale=scale,
                    )[0]
                    for item in sensitivities
                )
                resolved_scale = scale
            else:
                raise ValueError("Either eps or scale must be specified.")
            return (resolved_eps, delta), resolved_scale

        if isinstance(accountant, zCDPAccountant):
            if rho is not None and scale is not None:
                raise ValueError("rho and scale cannot be specified simultaneously.")
            if rho is not None:
                assert_rho(rho)
                # Split over explicit partition count.
                rho_each = rho / len(sensitivities)
                resolved_scale = [
                    resolve_gaussian_params_zcdp(item, rho=rho_each)[1]
                    for item in sensitivities
                ]
                resolved_rho = rho
            elif scale is not None:
                assert_gaussian_scale(scale)
                resolved_rho = sum(
                    resolve_gaussian_params_zcdp(item, scale=scale)[0]
                    for item in sensitivities
                )
                resolved_scale = scale
            else:
                raise ValueError("Either rho or scale must be specified.")
            return resolved_rho, resolved_scale

        if isinstance(accountant, RDPAccountant):
            if isinstance(accountant.parent, RDPSubsamplingAccountant):
                raise DPError("Subsampled RDP is not supported with partitioned distances")
            if scale is None:
                raise ValueError("scale must be specified when using the Gaussian mechanism under RDP.")
            assert_gaussian_scale(scale)
            total_budget: RDPBudgetType = {a: 0.0 for a in accountant.alpha}
            for item in sensitivities:
                elem_budget, _ = resolve_gaussian_params_rdp(
                    item,
                    accountant.alpha,
                    scale=scale,
                )
                for a in accountant.alpha:
                    total_budget[a] += elem_budget[a]
            return total_budget, scale

        raise RuntimeError("Gaussian mechanism requires an Approx, zCDP, or RDP accountant")

    assert_sensitivity(float(sensitivity))

    if isinstance(accountant, PureDPAccountant):
        raise DPError("Gaussian mechanism cannot be used under Pure DP")

    if isinstance(accountant, ApproxDPAccountant):
        resolved_eps, resolved_scale = resolve_gaussian_params_approx(
            float(sensitivity),
            eps=eps,
            delta=delta,
            scale=scale,
        )
        assert delta is not None
        return (resolved_eps, delta), resolved_scale

    if isinstance(accountant, zCDPAccountant):
        resolved_rho, resolved_scale = resolve_gaussian_params_zcdp(
            float(sensitivity),
            rho=rho,
            scale=scale,
        )
        return resolved_rho, resolved_scale

    if isinstance(accountant, RDPAccountant):
        sampling_rate: float | None = None
        if isinstance(accountant.parent, RDPSubsamplingAccountant):
            sampling_rate = accountant.parent.sampling_rate
        return resolve_gaussian_params_rdp(
            float(sensitivity),
            accountant.alpha,
            scale=scale,
            sampling_rate=sampling_rate,
        )

    raise RuntimeError("Gaussian mechanism requires an Approx, zCDP, or RDP accountant")


# Exponential mechanism budget branch.
def resolve_exponential_budget(
    sensitivity: float,
    accountant: Accountant[Any],
    *,
    eps: float | None = None,
    rho: float | None = None,
) -> tuple[BudgetType, float]:
    assert_sensitivity(sensitivity)

    if isinstance(accountant, PureDPAccountant):
        assert eps is not None
        assert_eps(eps)
        return eps, eps

    if isinstance(accountant, ApproxDPAccountant):
        assert eps is not None
        assert_eps(eps)
        return (eps, 0.0), eps

    if isinstance(accountant, zCDPAccountant):
        # Pure-DP epsilon implies the zCDP bound rho = epsilon^2 / 8.
        if eps is not None and rho is not None:
            raise ValueError("only one of eps and rho should be specified")
        if eps is not None:
            assert_eps(eps)
            resolved_rho = eps * eps / 8.0
            return resolved_rho, eps
        if rho is not None:
            assert_rho(rho)
            resolved_eps = math.sqrt(8.0 * rho)
            return rho, resolved_eps
        raise ValueError("eps or rho should be specified")

    raise RuntimeError("Exponential mechanism requires a Pure, Approx, or zCDP accountant")


def _privint_scores_payload(scores: Sequence[Any]) -> tuple[list[float], float, Accountant] | None:
    if not _is_privint_score_sequence(scores):
        return None

    # Private scores contribute their values, maximum sensitivity, and least
    # shared compatible accountant.
    values = [float(score._value) for score in scores]
    sensitivity = max(score._bound for score in scores)
    accountants = [
        score.accountant
        for score in scores
        if not isinstance(score.accountant, DummyAccountant)
    ]
    if not accountants:
        accountant = DummyAccountant()
    else:
        lsca_accountant = get_lsca_of_same_family(accountants)
        accountant = (
            lsca_accountant.get_parent()
            if isinstance(lsca_accountant, ParallelAccountant)
            else lsca_accountant
        )
    return values, float(sensitivity), accountant


def _privfloat_scores_payload(scores: Sequence[Any]) -> tuple[list[float], float, Accountant] | None:
    if not _is_privfloat_score_sequence(scores):
        return None

    # Same structure as the PrivInt path, using fixed-point dyadic slots.
    values = [float(score._valueInt / (2 ** score._k)) for score in scores]
    sensitivity = max(float(score._boundInt / (2 ** score._k)) for score in scores)
    accountants = [
        score.accountant
        for score in scores
        if not isinstance(score.accountant, DummyAccountant)
    ]
    if not accountants:
        accountant = DummyAccountant()
    else:
        lsca_accountant = get_lsca_of_same_family(accountants)
        accountant = (
            lsca_accountant.get_parent()
            if isinstance(lsca_accountant, ParallelAccountant)
            else lsca_accountant
        )
    return values, float(sensitivity), accountant


def _is_privint_score_sequence(scores: Sequence[Any]) -> bool:
    if not scores or not any(isinstance(score, PrivInt) for score in scores):
        return False
    if not all(isinstance(score, PrivInt) for score in scores):
        raise TypeError("PrivInt scores cannot be mixed with public scores")
    return True


def _is_privfloat_score_sequence(scores: Sequence[Any]) -> bool:
    if not scores or not any(isinstance(score, PrivFloat) for score in scores):
        return False
    if not all(isinstance(score, PrivFloat) for score in scores):
        raise TypeError("PrivFloat scores cannot be mixed with public scores")
    return True


def _exponential_mechanism_privint(
    scores: Sequence[PrivInt],
    *,
    eps: float | None = None,
    rho: float | None = None,
    negate: bool = False,
) -> int:
    score_values, sensitivity, accountant = _privint_scores_payload(scores)  # type: ignore[misc]
    if negate:
        score_values = [-score for score in score_values]
    return _exponential_mechanism_core(
        score_values,
        sensitivity=sensitivity,
        accountant=accountant,
        eps=eps,
        rho=rho,
    )


def _exponential_mechanism_privfloat(
    scores: Sequence[PrivFloat],
    *,
    eps: float | None = None,
    rho: float | None = None,
    negate: bool = False,
) -> int:
    score_values, sensitivity, accountant = _privfloat_scores_payload(scores)  # type: ignore[misc]
    if negate:
        score_values = [-score for score in score_values]
    return _exponential_mechanism_core(
        score_values,
        sensitivity=sensitivity,
        accountant=accountant,
        eps=eps,
        rho=rho,
    )


@egrpc.function
def _argmax_priv_int(
    scores: list[PrivInt],
    *,
    eps: float | None = None,
    rho: float | None = None,
    mech: str = "exp",
) -> int:
    if mech != "exp":
        raise ValueError(f"Unknown DP mechanism: '{mech}'")
    return _exponential_mechanism_privint(scores, eps=eps, rho=rho)


@egrpc.function
def _argmin_priv_int(
    scores: list[PrivInt],
    *,
    eps: float | None = None,
    rho: float | None = None,
    mech: str = "exp",
) -> int:
    if mech != "exp":
        raise ValueError(f"Unknown DP mechanism: '{mech}'")
    return _exponential_mechanism_privint(scores, eps=eps, rho=rho, negate=True)


@egrpc.function
def _argmax_priv_float(
    scores: list[PrivFloat],
    *,
    eps: float | None = None,
    rho: float | None = None,
    mech: str = "exp",
) -> int:
    if mech != "exp":
        raise ValueError(f"Unknown DP mechanism: '{mech}'")
    return _exponential_mechanism_privfloat(scores, eps=eps, rho=rho)


@egrpc.function
def _argmin_priv_float(
    scores: list[PrivFloat],
    *,
    eps: float | None = None,
    rho: float | None = None,
    mech: str = "exp",
) -> int:
    if mech != "exp":
        raise ValueError(f"Unknown DP mechanism: '{mech}'")
    return _exponential_mechanism_privfloat(scores, eps=eps, rho=rho, negate=True)


def _exponential_mechanism_core(
    score_values: Sequence[float],
    *,
    sensitivity: float,
    accountant: Accountant,
    eps: float | None = None,
    rho: float | None = None,
) -> int:
    budget, resolved_eps = resolve_exponential_budget(
        sensitivity,
        accountant,
        eps=eps,
        rho=rho,
    )

    exponents = [resolved_eps * score / sensitivity / 2.0 for score in score_values]
    max_exponent = float(_np.max(exponents))
    probabilities = _np.asarray([_np.exp(x - max_exponent) for x in exponents], dtype=_np.float64)
    probabilities = probabilities / probabilities.sum()
    result = int(_np.random.choice(len(score_values), p=probabilities))

    accountant.spend(budget)  # type: ignore[arg-type]
    return result


@egrpc.function
def exponential_mechanism(
    scores: Sequence[float],
    *,
    sensitivity: float,
    accountant: Accountant,
    eps: float | None = None,
    rho: float | None = None,
) -> int:
    # This RPC entrypoint receives public scores plus the verified or global
    # sensitivity and accountant explicitly.
    if len(scores) == 0:
        raise ValueError("scores must have at least one element.")

    return _exponential_mechanism_core(
        [float(score) for score in scores],
        sensitivity=sensitivity,
        accountant=accountant,
        eps=eps,
        rho=rho,
    )


_exponential_mechanism_egrpc = exponential_mechanism


def exponential_mechanism(
    scores: Sequence[Any],
    *,
    sensitivity: float | None = None,
    accountant: Accountant | None = None,
    eps: float | None = None,
    rho: float | None = None,
) -> int:
    if len(scores) == 0:
        raise ValueError("scores must have at least one element.")

    if _is_privint_score_sequence(scores):
        return _argmax_priv_int(list(scores), eps=eps, rho=rho)
    if _is_privfloat_score_sequence(scores):
        return _argmax_priv_float(list(scores), eps=eps, rho=rho)
    if sensitivity is None or accountant is None:
        raise TypeError("public scores require sensitivity and accountant")
    return _exponential_mechanism_egrpc(
        scores,  # type: ignore[arg-type]
        sensitivity=sensitivity,
        accountant=accountant,
        eps=eps,
        rho=rho,
    )


@egrpc.function
def argmax(
    scores: Sequence[float],
    *,
    sensitivity: float,
    accountant: Accountant,
    eps: float | None = None,
    rho: float | None = None,
    mech: str = "exp",
) -> int:
    if mech != "exp":
        raise ValueError(f"Unknown DP mechanism: '{mech}'")
    if len(scores) == 0:
        raise ValueError("scores must have at least one element.")
    return _exponential_mechanism_core(
        [float(score) for score in scores],
        sensitivity=sensitivity,
        accountant=accountant,
        eps=eps,
        rho=rho,
    )


_argmax_egrpc = argmax


def argmax(
    scores: Sequence[Any],
    *,
    sensitivity: float | None = None,
    accountant: Accountant | None = None,
    eps: float | None = None,
    rho: float | None = None,
    mech: str = "exp",
) -> int:
    if mech != "exp":
        raise ValueError(f"Unknown DP mechanism: '{mech}'")
    if _is_privint_score_sequence(scores):
        return _argmax_priv_int(list(scores), eps=eps, rho=rho, mech=mech)
    if _is_privfloat_score_sequence(scores):
        return _argmax_priv_float(list(scores), eps=eps, rho=rho, mech=mech)
    if sensitivity is None or accountant is None:
        raise TypeError("public scores require sensitivity and accountant")
    return _argmax_egrpc(
        scores,  # type: ignore[arg-type]
        sensitivity=sensitivity,
        accountant=accountant,
        eps=eps,
        rho=rho,
    )


@egrpc.function
def argmin(
    scores: Sequence[float],
    *,
    sensitivity: float,
    accountant: Accountant,
    eps: float | None = None,
    rho: float | None = None,
    mech: str = "exp",
) -> int:
    if mech != "exp":
        raise ValueError(f"Unknown DP mechanism: '{mech}'")
    if len(scores) == 0:
        raise ValueError("scores must have at least one element.")
    return _exponential_mechanism_core(
        [-float(score) for score in scores],
        sensitivity=sensitivity,
        accountant=accountant,
        eps=eps,
        rho=rho,
    )


_argmin_egrpc = argmin


def argmin(
    scores: Sequence[Any],
    *,
    sensitivity: float | None = None,
    accountant: Accountant | None = None,
    eps: float | None = None,
    rho: float | None = None,
    mech: str = "exp",
) -> int:
    if mech != "exp":
        raise ValueError(f"Unknown DP mechanism: '{mech}'")
    if _is_privint_score_sequence(scores):
        return _argmin_priv_int(list(scores), eps=eps, rho=rho, mech=mech)
    if _is_privfloat_score_sequence(scores):
        return _argmin_priv_float(list(scores), eps=eps, rho=rho, mech=mech)
    if sensitivity is None or accountant is None:
        raise TypeError("public scores require sensitivity and accountant")
    return _argmin_egrpc(
        scores,  # type: ignore[arg-type]
        sensitivity=sensitivity,
        accountant=accountant,
        eps=eps,
        rho=rho,
    )


def _wrap_noise_result(value: Any, data: Any) -> Any:
    if isinstance(value, _pd.Series):
        return _pd.Series(data, index=value.index, name=value.name)
    if isinstance(value, _pd.DataFrame):
        return _pd.DataFrame(data, index=value.index, columns=value.columns)
    if isinstance(value, _np.ndarray):
        return _np.asarray(data)
    return float(data)


def _validate_partitioned_sensitivity_shape(
    value: Any,
    sensitivity: float | Sequence[float],
) -> None:
    if isinstance(sensitivity, Real):
        return

    sensitivity_len = len(sensitivity)
    if isinstance(value, _pd.Series):
        expected = len(value)
    elif isinstance(value, _pd.DataFrame):
        expected = len(value.columns)
    else:
        raise ValueError("partitioned sensitivity is only supported for pandas Series/DataFrame")

    if sensitivity_len != expected:
        raise ValueError("partitioned sensitivity length does not match the legacy mechanism axis")


def laplace_mechanism(
    value: Any,
    *,
    sensitivity: float | Sequence[float],
    accountant: Accountant[Any],
    eps: float | None = None,
    scale: float | None = None,
) -> Any:
    # Legacy overloads extracted sensitivity and accountant from private-term
    # objects. This explicit entrypoint keeps the same budget/noise branches
    # after those fields are supplied by verified aggregate metadata.
    budget, resolved_scale = resolve_laplace_budget(
        sensitivity,
        accountant,
        eps=eps,
        scale=scale,
    )
    _validate_partitioned_sensitivity_shape(value, sensitivity)
    # The legacy scalar branch returns a scalar noise draw, while
    # Series/DataFrame/NDArray branches rely on loc-shaped draws.
    size = () if not isinstance(value, (_pd.Series, _pd.DataFrame, _np.ndarray)) else None
    data = _np.random.laplace(loc=value, scale=resolved_scale, size=size)
    accountant.spend(budget)  # type: ignore[arg-type]
    return _wrap_noise_result(value, data)


def gaussian_mechanism(
    value: Any,
    *,
    sensitivity: float | Sequence[float],
    accountant: Accountant[Any],
    eps: float | None = None,
    delta: float | None = None,
    rho: float | None = None,
    scale: float | None = None,
) -> Any:
    # Explicit value+sensitivity+accountant form of the copied Gaussian
    # scalar/Series/DataFrame/NDArray branches.
    budget, resolved_scale = resolve_gaussian_budget(
        sensitivity,
        accountant,
        eps=eps,
        delta=delta,
        rho=rho,
        scale=scale,
    )
    _validate_partitioned_sensitivity_shape(value, sensitivity)
    data = _np.random.normal(loc=value, scale=resolved_scale)
    accountant.spend(budget)  # type: ignore[arg-type]
    return _wrap_noise_result(value, data)


def reveal_aggregate_value(
    value: Any,
    bound: Sequence[AggBound],
    accountant: Accountant[Any],
    *,
    eps: float | None = None,
    delta: float | None = None,
    rho: float | None = None,
    scale: float | None = None,
    mech: str = "laplace",
) -> Any:
    if mech == "laplace":
        sensitivities = laplace_agg_bound_sensitivities(bound)
        sensitivity: float | Sequence[float]
        sensitivity = sensitivities[0] if len(sensitivities) == 1 else sensitivities
        return laplace_mechanism(
            value,
            sensitivity=sensitivity,
            accountant=accountant,
            eps=eps,
            scale=scale,
        )
    elif mech == "gaussian":
        sensitivities = gaussian_agg_bound_sensitivities(bound)
        sensitivity: float | Sequence[float]
        sensitivity = sensitivities[0] if len(sensitivities) == 1 else sensitivities
        return gaussian_mechanism(
            value,
            sensitivity=sensitivity,
            accountant=accountant,
            eps=eps,
            delta=delta,
            rho=rho,
            scale=scale,
        )
    else:
        raise ValueError(f"Unknown DP mechanism: '{mech}'")
