# Scientific checks

For a milestone or release, open **Actions → CI → Run workflow**, select the candidate branch and run it.
Wait for **Scientific regression** and check **Build and deploy documentation** on the candidate PR.
The manual CI run covers both Julia platforms and the independent Cantera comparison.
Run it before tagging. The manual trigger becomes available once the workflow is on the default branch. TagBot uses the repository token. [GitHub suppresses push workflows from that token](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow).

## When tests run

| Event | Previous CI | Current CI |
| --- | --- | --- |
| Ordinary PR | Full on both platforms and Cantera | Linux core plus affected suites, macOS compatibility or core and bulk, Cantera for surface changes |
| Only README, changelog or Markdown and images in `docs/src` | Full | Plan checks and Documenter |
| Unknown, shared, dependency or CI change | Full | Full |
| Push to main or master | Full | Full unless the previous tip is the first parent and only documentation changed |
| Monday and Thursday at 03:17 UTC | Smoke to warm caches | Full |
| Manual dispatch, tag push or merge queue | No scientific workflow | Full |

Documenter used to filter PRs by path. It now builds on every PR, merge queue entry, main or master push and tag push.
On PRs, [examples.jl](examples.jl) runs selected demos when their source or related page changes.
It covers bulk phases, mol state, reactors, custom rate laws, ignition and interfaces. Documenter's doctest policy stays unchanged.
New commits cancel outdated PR runs. Preview cleanup, CompatHelper and TagBot retain their triggers.

[plan.py](plan.py) checks both parents of the PR merge commit before it compares the base with the tree under test.
It reads the local Git diff with NUL separators and rename detection disabled.
A deletion, rename, type change, empty or unavailable diff, or unrecognized path requires full regression.
Changes to several known modules select the union of their suites.

| Change | Additional Linux coverage |
| --- | --- |
| Bulk inputs, reactor or consistency | All bulk tests and mol |
| Bulk geometry or selected interface implementations | Bulk, mol, interfaces, M7 and independent Cantera |
| Catalyst interop | Catalyst, phase system, reactor, Brusselator and mol |
| Parameter VJP | Adjoint, adjoint sensitivity, VJP and mol |
| A test in a named suite | Its suite |
| Shared kinetics, phases, YAML, mechanisms, Jacobian, common lowering, new modules or other tests | Full |

For example, the interface phase validators also serve bulk inputs, and the Jacobian implementation supplies VJP expressions.
Only the exact source paths in [plan.py](plan.py) qualify for narrower runs.
Changes to the root project, fixtures or test entry points also run everything.
Whenever Linux selects bulk, macOS also runs the core and all bulk tests.
The [B9 volume assertion failed on macOS in #98](https://github.com/VANvonZHANG/ChemMechSim.jl/actions/runs/53275193756/job/164984901914).

**Scientific regression** checks the plan, Julia matrix and Cantera results on every run.
An unexpected omission, failure or cancellation fails the check. Documenter reports separately.
If branch protection is enabled, require those two stable checks. A conditional job on its own can report a skip.

## How to reproduce a run

Use Julia 1.12 and Python 3.11 from the repository root. These commands print the complete file mapping and test the scheduler.

```sh
python3 ci/suites.py
python3 -m unittest discover -s ci -v
```

The mapping expands the default branch of [runtests.jl](../test/runtests.jl), including the interface and M7 drivers.
The Linux core includes units, data types, thermodynamics, kinetics, smoke, conservation and the analytic decay test.
Each process loads `helpers.jl` before its tests. The full suite retains file order across three consecutive processes.
The first ends before adjoint work, the second ends after parameter VJP, and the third includes GRI, large mechanisms and interfaces.
This releases compiled code between batches at the cost of repeated compilation.
In particular, units and types must precede thermodynamics because the equilibrium test inspects registered constants.

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=2
export CI_COVERAGE=true
python3 ci/run.py fast
python3 ci/run.py compat
python3 ci/run.py fast bulk mol
python3 -m pip install cantera==3.2.0 scipy==1.17.1
python3 ci/run.py full
```

Full and surface runs need the Python references. Use the same Python environment for the independent comparison.

```sh
export M7_REFERENCE_DIR="$PWD/build/cantera/reference"
export M7_REPORT_DIR="$PWD/build/cantera/report"
julia --project=test/platinum -e 'using Pkg; Pkg.instantiate()'
python3 test/cantera_reference.py
python3 ci/run.py cantera
```

Both Cantera consumers use the same fresh references. CI verifies both platinum groups and checks every M7 case and balance against the mechanism inventory. The comparison runs without case filters.
For the original local regression, use `julia --project=. -e 'using Pkg; Pkg.test()'`.

## How to audit coverage and cost

[run.jl](run.jl) passes the selected files to `Pkg.test`, which prepares the test target, flags and working directory.
Only CI preloads [select.jl](select.jl). Its string method calls the original untyped `timed_include` for selected files.
The planner checks the default order against the files on disk. [run.py](run.py) checks the exit status, file starts, timings,
successful completions and outer test group names in order. A new dynamic outer group or a different driver syntax needs a scheduler review.
For a change to the batches, compare the ordered group names and assertion counts with a default run on the same source and dependencies.

The job summary reports the plan, Julia cache result, test times, counts and sampled process group RSS.
Samples include Pkg and its children, can count shared pages twice and can miss short peaks.
Use job durations for runner minutes, including setup and cache transfers. Sum them across jobs and compare like runners and cache states.
CI restores the most recent depot for the same OS, architecture, Julia patch, job and project files.
Package resolution and reference generation still run. After a successful job, CI fingerprints the installed
package directories, including test-only dependencies. It saves a snapshot on a miss, at the start of a new
week or when the installed versions change. This lets later runs reuse dependencies compiled after a registry
update. A cache hit can still require compilation when package versions change.
