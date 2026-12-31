# Full platinum comparison

Run this integration test from the repository root with Julia 1.12 and Python 3.11.
The separate test environment keeps Sundials and Python out of the library dependencies.

```sh
python3 -m venv /tmp/cms-cantera
/tmp/cms-cantera/bin/python -m pip install cantera==3.2.0
julia --project=test/platinum -e 'using Pkg; Pkg.instantiate()'
PYTHON=/tmp/cms-cantera/bin/python julia --project=test/platinum test/platinum/runtests.jl
```

Cantera resolves the gas subset in its bundled ptcombust.yaml. Julia loads that gas
mechanism and translates the original surface rows, including two separate oxygen
adsorption channels, coverage energy shifts and three reversible reactions. Gas and
surface rate evaluation use independent implementations. Both integrations use the
CVODE family. All temporary mechanism files and reference trajectories are removed
after the comparison.

The test checks 32 gas concentrations, 11 coverages including the reconstructed
vacancy, the coverage sum and temperature on a common grid over one second.
Each initial temperature (900 or 1100 K) has an isothermal case and two adiabatic
constant-volume cases. CH4/O2/Ar mole ratios are 0.095/0.21/0.79 or 0.095/0.21/1.50.
The diluted cases stay below 3000 K. The undiluted adiabatic cases extrapolate some
NASA7 fits above 3000 K and serve only as numerical comparisons.

The test adapter supplies a shared temperature state and the gas internal-energy
balance, with wall sources included and no separate solid heat capacity. The three
reverse surface prefactors use the instantaneous NASA7 Gibbs energy difference.
These assumptions and the surface YAML reader are specific to this fixture.
