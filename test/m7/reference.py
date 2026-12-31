"""Generate numerical references using the original input files and Cantera 3.2.0."""
import csv
import hashlib
from pathlib import Path

import cantera as ct
import numpy as np
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reference"
DATA = ROOT / "data"
SETTINGS = YAML(typ="safe").load(ROOT / "cases.yaml")
TEMPERATURES = [298.14, 298.15, 298.16, 599.99, 600, 600.01, 700, 999.99, 1000, 1000.01, 1500.01]


def sample_times(case):
    if case["test"] != "CT4":
        return np.r_[0.0, np.logspace(-12, 1, 261)]
    if "center_us" not in case:
        return np.r_[0.0, np.logspace(-12, 0, 301)]
    center = case["center_us"]
    times = np.r_[
        0.0,
        np.logspace(-12, 0, 361),
        np.linspace(0, center * 1e-6, 251),
        (center + np.arange(-800, 801) * 0.05) * 1e-6,
        (center + np.arange(-750, 751, 4)) * 1e-6,
    ]
    return np.unique(np.round(times, 16))


def mechanism(case):
    files = [str(DATA / f) for f in case["files"]]
    gas = ct.Solution(files[0], "gas")
    specs = SETTINGS["installations"][case["install"]]
    surfaces = []
    for spec in specs:
        name = spec["phase"]
        file = files[0] if len(files) == 1 else str(DATA / f"{name}.yaml")
        surfaces.append(ct.Interface(file, name, [gas]))
    return gas, surfaces, specs


def rates(phase, instance, state, writer):
    qf, qr, qnet = (phase.forward_rates_of_progress, phase.reverse_rates_of_progress,
                    phase.net_rates_of_progress)
    kf, kr, kc = (phase.forward_rate_constants, phase.reverse_rate_constants,
                  phase.equilibrium_constants)
    for j, row in enumerate(phase.reactions()):
        reactants = sum(row.reactants.values())
        products = sum(row.products.values())
        order = sum((row.reactants | row.orders).values())
        coefficients = ["-", "-", "-"]
        if instance != "gas":
            coefficients = [kf[j] * 1e3**(1 - order), kr[j] * 1e3**(1 - products),
                            kc[j] * 1e3**(products - reactants) if row.reversible else "-"]
        writer.writerow([phase.T, instance, j+1, row.equation, int(row.reversible),
                         1e3*qf[j], 1e3*qr[j], 1e3*qnet[j], *coefficients, state])


def probes(label, case):
    gas, surfaces, specs = mechanism(case)
    temperatures = TEMPERATURES if case["test"] == "CT8" else [case["T"]]
    with (OUT / f"{label}.rates.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["K", "instance", "row", "equation", "reversible",
                         "forward", "reverse", "net", "kf", "kr", "Kc", "state"])
        for temperature in temperatures:
            gas.TPX = temperature, case["P"], np.arange(1, gas.n_species + 1, dtype=float)
            rates(gas, "gas", "positive", writer)
            for spec, surface in zip(specs, surfaces):
                surface.TP = temperature, case["P"]
                surface.coverages = np.arange(1, surface.n_species + 1, dtype=float)
                rates(surface, spec["id"], "positive", writer)
        gas.TPX = case["T"], case["P"], SETTINGS["mixtures"][case["X"]]
        rates(gas, "gas", "initial", writer)
        for spec, surface in zip(specs, surfaces):
            surface.TP = case["T"], case["P"]
            surface.coverages = spec["coverages"]
            rates(surface, spec["id"], "initial", writer)


def thermodynamics(case):
    gas, surfaces, _ = mechanism(case)
    with (OUT / "thermo.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["K", "phase", "species", "cp", "h", "s", "g"])
        for t in TEMPERATURES:
            for phase in [gas, *surfaces]:
                for sp in phase.species():
                    m = sp.thermo
                    writer.writerow([t, phase.name, sp.name, m.cp(t)/1e3, m.h(t)/1e3,
                                     m.s(t)/1e3, (m.h(t)-t*m.s(t))/1e3])


def trajectory(label, case):
    gas, surfaces, specs = mechanism(case)
    gas.TPX = case["T"], case["P"], SETTINGS["mixtures"][case["X"]]
    energy = "on" if case.get("energy") == "adiabatic" else "off"
    reactor = ct.IdealGasReactor(gas, energy=energy, volume=1.0, clone=False)
    walls = []
    header = ["time_s", "T_K", *gas.species_names]
    for surface, spec in zip(surfaces, specs):
        surface.TP = case["T"], case["P"]
        surface.coverages = spec["coverages"]
        area = spec.get("area_per_volume")
        if area is None:
            area = 4 * np.pi * spec["radius"]**2 * spec["number_density"]
        walls.append(ct.ReactorSurface(surface, reactor, A=area, clone=False))
        header.extend(f"{spec['id']}:{name}" for name in surface.species_names)
    net = ct.ReactorNet([reactor])
    net.atol, net.rtol, net.max_steps = 1e-23, 1e-11, 1_000_000
    net.initialize()
    times = sample_times(case)
    with (OUT / f"{label}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        for t in times:
            if t:
                net.advance(float(t))
            row = [t, gas.T, *(gas.concentrations * 1e3), *np.concatenate([w.coverages for w in walls])]
            assert len(row) == len(header) and np.isfinite(row).all()
            writer.writerow(row)
    print(label, len(times), gas.T, gas.n_reactions, [s.n_reactions for s in surfaces])


if __name__ == "__main__":
    if ct.__version__ != "3.2.0":
        raise RuntimeError(f"Expected Cantera 3.2.0, got {ct.__version__}")
    OUT.mkdir(exist_ok=True)
    cases = SETTINGS["cases"]
    thermodynamics(cases["film"])
    for name, config in cases.items():
        probes(name, config)
        trajectory(name, config)
    with (OUT / "SHA256SUMS").open("w") as sums:
        for file in [ROOT / "cases.yaml", *sorted(DATA.rglob("*.yaml"))]:
            print(hashlib.sha256(file.read_bytes()).hexdigest(), " " + str(file.relative_to(ROOT)), file=sums)
