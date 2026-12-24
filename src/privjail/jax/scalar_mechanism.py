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

# Releases for the (unverified) JAX sensitivity tracking. Noise parameters
# are resolved with the same helpers as the verified core.

from __future__ import annotations
from typing import Any

import numpy as _np
import egrpc

from ..accountants import Accountant, BudgetType, PureDPAccountant, ApproxDPAccountant, zCDPAccountant, RDPAccountant, RDPSubsamplingAccountant
from ..mechanism import (
    assert_sensitivity,
    resolve_laplace_params,
    resolve_gaussian_params_approx,
    resolve_gaussian_params_zcdp,
    resolve_gaussian_params_rdp,
)
from ..util import DPError
from .prisoner import SensitiveInt, SensitiveFloat

def spend_gaussian(accountant  : Accountant[Any],
                   *,
                   sensitivity : float,
                   scale       : float,
                   delta       : float | None,
                   ) -> None:
    budget : BudgetType

    if isinstance(accountant, PureDPAccountant):
        raise DPError("Gaussian mechanism cannot be used under Pure DP")

    elif isinstance(accountant, ApproxDPAccountant):
        if delta is None:
            raise ValueError("delta must be specified for an ApproxDPAccountant.")
        epsilon, _ = resolve_gaussian_params_approx(sensitivity, delta=delta, scale=scale)
        budget = (epsilon, delta)

    elif isinstance(accountant, zCDPAccountant):
        budget, _ = resolve_gaussian_params_zcdp(sensitivity, scale=scale)

    elif isinstance(accountant, RDPAccountant):
        sampling_rate = accountant.parent.sampling_rate if isinstance(accountant.parent, RDPSubsamplingAccountant) else None
        budget, _ = resolve_gaussian_params_rdp(sensitivity,
                                                accountant.alpha,
                                                scale=scale,
                                                sampling_rate=sampling_rate)

    else:
        raise TypeError(f"Unsupported accountant for Gaussian release: {type(accountant).__name__}.")

    accountant.spend(budget)  # type: ignore[arg-type]

@egrpc.function
def laplace_scalar(prisoner : SensitiveInt | SensitiveFloat,
                   *,
                   eps      : float | None = None,
                   scale    : float | None = None,
                   ) -> float:
    sensitivity = float(prisoner._distance.max())
    assert_sensitivity(sensitivity)

    resolved_eps, resolved_scale = resolve_laplace_params(sensitivity, eps=eps, scale=scale)

    if isinstance(prisoner.accountant, PureDPAccountant):
        prisoner.accountant.spend(resolved_eps)
    elif isinstance(prisoner.accountant, ApproxDPAccountant):
        prisoner.accountant.spend((resolved_eps, 0.0))
    else:
        raise DPError(f"Laplace mechanism cannot be used under {type(prisoner.accountant).__name__}")

    return float(_np.random.laplace(loc=prisoner._value, scale=resolved_scale))

@egrpc.function
def gaussian_scalar(prisoner : SensitiveInt | SensitiveFloat,
                    *,
                    eps      : float | None = None,
                    delta    : float | None = None,
                    rho      : float | None = None,
                    scale    : float | None = None,
                    ) -> float:
    sensitivity = float(prisoner._distance.max())
    assert_sensitivity(sensitivity)

    accountant = prisoner.accountant
    if isinstance(accountant, ApproxDPAccountant):
        _, resolved_scale = resolve_gaussian_params_approx(sensitivity, eps=eps, delta=delta, scale=scale)
    elif isinstance(accountant, zCDPAccountant):
        _, resolved_scale = resolve_gaussian_params_zcdp(sensitivity, rho=rho, scale=scale)
    elif scale is not None:
        resolved_scale = scale
    else:
        raise ValueError("scale must be specified.")

    spend_gaussian(accountant, sensitivity=sensitivity, scale=resolved_scale, delta=delta)

    return float(_np.random.normal(loc=prisoner._value, scale=resolved_scale))
