"""Regenerate soot_ozone_ref.csv with SciPy and molecular number densities.

Shiraiwa et al. (2009), §4.1 and Table 5, doi:10.5194/acp-9-9571-2009.
We assume a saturation water vapor pressure of 3150 Pa at 298 K.
"""

import argparse
import csv
from math import pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

SITES = 1 / 1.7e-15  # sites/cm²
PAH = 1e14  # molecules/cm²
K = 2.7e-17  # cm²/(molecule s)
KT = 1.380649e-23 * 298
V_O3 = 1e-3 * 100 * sqrt(KT * 6.02214076e23 / (2 * pi * 0.048))  # cm/s
V_H2O = 4e-4 * 100 * sqrt(KT * 6.02214076e23 / (2 * pi * 0.018))

CASES = [
    ("bath", 100, 0, 0.001),
    ("bath", 100, 0.25, 0.001),
    ("bath", 30, 0.25, 0.001),
    ("bath", 1000, 0, 0.001),
    ("bath", 10000, 0, 0.001),
    ("bath", 100000, 0, 0.001),
    ("closed", 100, 0.25, 0.1),
    ("closed", 100, 0, 0.001),
]


def reference(boundary, ozone_ppb, rh, area_m_inv, method, rtol):
    ozone = 101300 * ozone_ppb * 1e-9 / KT / 1e6
    water = 3150 * rh / KT / 1e6
    depletion_area = {"bath": 0, "closed": area_m_inv / 100}[boundary]  # cm²/cm³

    def rates(t, state):
        x, y, remaining = state
        free = 1 - x - y
        gas_o3 = ozone - depletion_area * (SITES * x + PAH * (1 - remaining))
        gas_h2o = water - depletion_area * SITES * y
        return (
            V_O3 * gas_o3 * free / SITES - x / 10 - K * PAH * x * remaining,
            V_H2O * gas_h2o * free / SITES - y / 1e-4,
            -K * SITES * x * remaining,
        )

    sol = solve_ivp(
        rates, (0, 600), (0, 0, 1), method=method, rtol=rtol, atol=rtol * 1e-3,
        t_eval=[60, 600], events=lambda t, state: state[2] - 0.5,
    )
    if not sol.success or len(sol.t_events[0]) != 1:
        raise RuntimeError(f"{method} failed to resolve one half-life. {sol.message}")
    return sol.t_events[0][0], *sol.y[:, 0], sol.y[2, 1]


def generate(output):
    rows = []
    for case in CASES:
        values = reference(*case, "Radau", 2e-10)
        check = reference(*case, "BDF", 1e-11)
        np.testing.assert_allclose(check, values, rtol=1e-7, atol=1e-13, err_msg=str(case))
        rows.append((*case, *(f"{v:.11g}" for v in values)))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["boundary", "ozone_ppb", "rh", "area_m_inv", "half_s",
                         "theta_o3_60", "theta_h2o_60", "remaining_60", "remaining_600"])
        writer.writerows(rows)


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[2] / "build/test-references/soot_ozone_ref.csv"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default)
    generate(parser.parse_args().output)
