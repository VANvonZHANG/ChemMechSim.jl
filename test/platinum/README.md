# Full platinum comparison

Run this integration test from the repository root with Julia 1.12 and Python 3.11.
The separate test environment keeps Sundials and Python out of the library dependencies.

```sh
python3 -m venv /tmp/cms-cantera
/tmp/cms-cantera/bin/python -m pip install cantera==3.2.0
julia --project=test/platinum -e 'using Pkg; Pkg.instantiate()'
PYTHON=/tmp/cms-cantera/bin/python julia --project=test/platinum test/platinum/runtests.jl
```

Julia reads the gas phase directly from the shared [platinum mechanism](../../examples/mechanism/ptcombust.yaml).
The CT3 adapter translates the surface rows, including two separate oxygen adsorption
channels, coverage energy shifts and three reversible reactions. Both integrations
use the CVODE family.

By default the [Cantera generator](../cantera_reference.py) writes the six reference
trajectories to a temporary directory for this run. Set `M7_REFERENCE_DIR` to a
[prepared reference directory](../m7/README.md) to reuse CT4's trajectories offline.
CI generates these files once, then runs both Julia comparisons.

The test checks 32 gas concentrations, 11 coverages including the reconstructed
vacancy, the coverage sum and temperature on a common grid over one second.
Each initial temperature (900 or 1100 K) has an isothermal case and two adiabatic
constant-volume cases. CH4/O2/Ar mole ratios are 0.095/0.21/0.79 or 0.095/0.21/1.50.
The diluted cases stay below 3000 K. The undiluted adiabatic cases extrapolate some
NASA7 fits above 3000 K and serve only as numerical comparisons.

The adapter reads the surface YAML and computes the three reverse rate factors
from the instantaneous NASA7 Gibbs energy difference. Both modes call
`couple` and `build_problem` directly. In the adiabatic runs the library evolves
one shared temperature using gas internal energy and the combined gas and wall
sources. Solid and adsorbate heat capacities are excluded.

## CT3 results

Julia 1.12.7 and Cantera 3.2.0 completed all six one-second trajectories on
2026-12-30. The isothermal cases used 302 sample times each. Each adiabatic
case used 2568, including a dense grid around ignition. The table gives
absolute errors over all times and species, plus the absolute error at the
last temperature sample. The site column is the largest absolute deviation
of total coverage from one.

| Case | Final K | Gas mol/m³ | Coverage | Temperature K | Final error K | Sites | Energy drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isothermal 900 | 900.00000 | 1.49e-12 | 3.04e-11 | 0 | 0 | 6.66e-16 | N/A |
| Isothermal 1100 | 1100.00000 | 1.04e-12 | 1.88e-11 | 0 | 0 | 4.44e-16 | N/A |
| Diluted 900 | 2861.36097 | 4.61e-11 | 2.38e-11 | 4.44e-8 | 8.84e-9 | 4.44e-16 | 2.10e-9 |
| Diluted 1100 | 2952.01802 | 2.36e-11 | 8.60e-12 | 3.62e-8 | 6.99e-9 | 4.44e-16 | 4.17e-12 |
| Undiluted 900 | 3106.14338 | 1.22e-8 | 4.01e-10 | 8.95e-6 | 1.29e-8 | 4.44e-16 | 2.95e-9 |
| Undiluted 1100 | 3166.62962 | 1.89e-9 | 6.11e-11 | 1.68e-6 | 5.43e-8 | 4.44e-16 | 1.60e-12 |

The integration test checks gas, coverage, temperature and final temperature
against limits of 1e-7, 1e-7, 1e-9 and 1e-9 for isothermal cases and
2e-5, 2e-6, 1e-2 and 1e-5 for adiabatic cases. The site limit is 2e-15.
Energy drift is the largest change in gas internal energy per volume divided
by the initial gas heat capacity per volume times initial temperature. The
test computes this diagnostic from the saved states using `u_molar` and
`cv_molar`. Isothermal reactors exchange heat to hold temperature fixed.

Sundials warns that CVODE ignores `isoutofdomain`. The adiabatic temperature
equation checks temperature and gas heat capacity directly. The test also
checks both quantities at every saved time in all six runs.
