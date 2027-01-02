"""Map the default Pkg.test order to CI suites and serial Julia processes."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "test"
CANTERA = ("platinum/runtests.jl", "m7/compare.jl")
SUPPORT = {"timed_include.jl", "reference_csv.jl", "platinum/platinum.jl"}
FAST = "units types thermo kinetics reaction species mechanism config stubs validation smoke lowering api"
COMPAT = "types reaction species mechanism config smoke"


def inventory():
    paths = []
    drivers = set()

    def read(driver):
        drivers.add(driver)
        lines = (TEST / driver).read_text().splitlines()
        if driver == "runtests.jl":
            lines = lines[lines.index("else") + 1:]
            if lines.pop() != "end":
                raise ValueError("Unrecognized test entry point")
        else:
            if lines.pop(0) != 'isdefined(@__MODULE__, :timed_include) || include("../timed_include.jl")':
                raise ValueError(f"Review the initialization in {driver}")
        for line in map(str.strip, lines):
            if not line or line.startswith("#"):
                continue
            if m := re.fullmatch(r'timed_include\("([\w/]+\.jl)"\)', line):
                paths.append(m[1])
            elif m := re.fullmatch(r'include\("(\w+/runtests\.jl)"\)', line):
                read(m[1])
            else:
                raise ValueError(f"Review {driver} before scheduling {line!r}")

    read("runtests.jl")
    files = {p.relative_to(TEST).as_posix() for p in TEST.rglob("*.jl")}
    expected = files - drivers - SUPPORT - set(CANTERA)
    if set(paths) != expected or len(paths) != len(expected) or paths[0] != "helpers.jl":
        raise ValueError(f"Duplicate, missing or unscheduled tests, check {set(paths) ^ expected}")
    for path in [TEST / p for p in CANTERA] + [
        ROOT / "examples/mechanism" / name for name in ("FFCM2.yaml", "gri30.yaml")
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths[1:]


def tests(names):
    return [f"test_{name}.jl" for name in names.split()]


def groups(files=None):
    if files is None:
        files = inventory()
    suites = {
        "fast": tests(FAST),
        "mol": tests("mol"),
        "catalyst": tests("catalyst_interop phase_system reactor brusselator"),
        "ad": tests("adjoint adjoint_sensitivity param_vjp"),
        "bulk": [p for p in files if p.startswith("test_bulk_")],
        "surface": [p for p in files if p.startswith(("interfaces/", "m7/"))],
    }
    assigned = [p for suite in suites.values() for p in suite]
    if len(assigned) != len(set(assigned)) or set(assigned) - set(files):
        raise ValueError("CI suite definitions disagree with test/runtests.jl")
    suites["other"] = [p for p in files if p not in assigned]
    return suites


def batches(selection):
    files = inventory()
    suites = groups(files)
    if selection == "compat":
        selected = tests(COMPAT)
    elif selection == "full":
        selected = files
    else:
        selected = [p for name in selection.split() for p in suites[name]]
    start = files.index("test_adjoint.jl")
    end = files.index("test_param_vjp.jl") + 1
    result = []
    for batch in (files[:start], files[start:end], files[end:]):
        chosen = [p for p in batch if p in selected]
        if chosen:
            result.append(["helpers.jl", *chosen])
    if not result or sum(len(b) - 1 for b in result) != len(selected):
        raise ValueError(f"Empty, duplicate or missing tests for {selection!r}")
    return result


if __name__ == "__main__":
    mapping = {p: name for name, files in groups().items() for p in files}
    for i, batch in enumerate(batches("full"), 1):
        for p in batch:
            print(f"Linux + macOS {i}\t{mapping.get(p, 'setup')}\ttest/{p}")
    for p in CANTERA:
        print(f"Cantera\tindependent\ttest/{p}")
