"""Compute PLOG rates for the Julia test grid using Cantera."""

import argparse
import csv
from pathlib import Path

import cantera as ct


def generate(output):
    # The balanced Cantera mechanism has the same PLOG coefficients and
    # first-order units as the parser fixture in test/data/plog_minimal.yaml.
    gas = ct.Solution(str(Path(__file__).with_name("plog_mech.yaml").resolve()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["T_K", "P_Pa", "k_fwd"])
        for temperature in (800, 1000, 1500, 2000, 2500):
            # Two samples below, between and above the pressure knots.
            for atm in (0.005, 0.05, 0.5, 5, 50, 500):
                pressure = atm * ct.one_atm
                gas.TP = temperature, pressure
                writer.writerow([float(temperature), pressure, gas.forward_rate_constants[0]])


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[2] / "build/test-references/plog_ref_rates.csv"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default)
    generate(parser.parse_args().output)
