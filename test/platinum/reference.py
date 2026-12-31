"""Export shared mechanism inputs and independent Cantera reference trajectories."""
import csv
import shutil
from pathlib import Path

import cantera as ct
import numpy as np

assert ct.__version__ == "3.2.0"
src = Path(ct.get_data_directories()[-1]) / "ptcombust.yaml"
shutil.copyfile(src, "ptcombust.yaml")
pressure = ct.one_atm
# Approximate transition centers in microseconds for denser output only.
cases = [
    ("base900", 900, 0.79, 20235),
    ("base1100", 1100, 0.79, 2854),
    ("dil900", 900, 1.5, 20923),
    ("dil1100", 1100, 1.5, 3416),
    ("iso900", 900, 0.79, None),
    ("iso1100", 1100, 0.79, None),
]


def sample_times(center):
    if center is None:
        return np.r_[0.0, np.logspace(-12, 0, 301)]
    times = np.r_[
        0.0,
        np.logspace(-12, 0, 361),
        np.linspace(0, center * 1e-6, 251),
        (center + np.arange(-800, 801) * 0.05) * 1e-6,
        (center + np.arange(-750, 751, 4)) * 1e-6,
    ]
    return np.unique(np.round(times, 16))


for label, temperature, ar, center in cases:
    surface = ct.Interface(str(src), "Pt_surf")
    gas = surface.adjacent["gas"]
    assert (gas.n_species, gas.n_reactions) == (32, 186)
    assert (surface.n_species, surface.n_reactions) == (11, 24)
    if label == "base900":
        units = {"length": "cm", "quantity": "mol", "activation-energy": "cal/mol"}
        gas.write_yaml("gas.yaml", units=units, precision=15)
        assert ct.Solution("gas.yaml").reaction_equations() == gas.reaction_equations()

    gas.TPX = temperature, pressure, dict(CH4=0.095, O2=0.21, AR=ar)
    surface.TP = temperature, pressure
    surface.coverages = "PT(S):0.5,H(S):0.5"
    energy = "off" if center is None else "on"
    reactor = ct.IdealGasReactor(gas, energy=energy, volume=1.0, clone=False)
    wall = ct.ReactorSurface(surface, reactor, A=100.0, clone=False)
    net = ct.ReactorNet([reactor])
    net.atol, net.rtol, net.max_steps = 1e-23, 1e-11, 1000000
    net.initialize()
    with open(f"ct_{label}.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_s", "T_K"] + gas.species_names + surface.species_names)
        for t in sample_times(center):
            if t:
                net.advance(float(t))
            writer.writerow([t, gas.T, *gas.concentrations * 1000, *wall.coverages])
