import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import suites
from run import check_cases, run, summaries, verify


class RunnerTests(unittest.TestCase):
    def test_inventory(self):
        batches = suites.batches("full")
        self.assertTrue(all(b[0] == "helpers.jl" for b in batches))
        files = [f for b in batches for f in b[1:]]
        self.assertEqual(files, suites.inventory())
        self.assertEqual(len(files), len(set(files)))
        self.assertEqual(files[:3], ["test_units.jl", "test_types.jl", "test_thermo.jl"])
        self.assertIn("test_smoke.jl", suites.batches("compat")[0])
        self.assertTrue(set(suites.tests("api lowering units kinetics thermo smoke"))
                        <= set(suites.batches("fast")[0]))
        self.assertEqual(suites.batches("fast mol ad")[1][1:], suites.groups()["ad"])

    def test_new_or_duplicate_file(self):
        with tempfile.TemporaryDirectory() as directory:
            test = Path(directory) / "test"
            shutil.copytree(suites.TEST, test, ignore=shutil.ignore_patterns("*.toml", "report", "reference"))
            with patch.object(suites, "TEST", test):
                (test / "test_new.jl").touch()
                with self.assertRaises(ValueError):
                    suites.inventory()
                driver = test / "runtests.jl"
                entry = '    timed_include("test_new.jl")\n'
                prefix = driver.read_text().removesuffix("end\n")
                driver.write_text(prefix + entry + "end\n")
                self.assertIn("test_new.jl", suites.batches("full")[-1])
                driver.write_text(prefix + 2 * entry + "end\n")
                with self.assertRaises(ValueError):
                    suites.inventory()

    def test_transcript(self):
        log = """Expected group kinetics
Running test/example.jl
Elapsed test/example.jl 1.001 s
Test Summary: | Pass  Total  Time
kinetics      |    3      3  1.0s
Completed test/example.jl
"""
        verify(log, ["example.jl"], list(summaries(log)))
        for bad in (log + log, log.replace("Completed", "Interrupted"),
                    log.replace("3      3", "2      3"), log.replace("kinetics ", "thermo "),
                    log + "Expected group missing\n", log.replace("Test Summary:", "")):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                verify(bad, ["example.jl"], list(summaries(bad)))

    def test_both_platinum_groups_are_required(self):
        log = "Test Summary: | Pass Total Time\nPt isothermal | 28 28 45.8s\n"
        with self.assertRaises(ValueError):
            verify(log, [], list(summaries(log)), "platinum/runtests.jl")
        log += "Test Summary: | Pass Total Time\nPt adiabatic | 60 60 17.0s\n"
        verify(log, [], list(summaries(log)), "platinum/runtests.jl")

    def test_all_cantera_balances(self):
        cases = {"base": {"test": "CT4"}, "ozone": {"test": "CT6"}}
        log = "M7 case base.explicit CT4\nM7 case base.eliminate CT4\nM7 case ozone.explicit CT6\n"
        check_cases(log, cases)
        for incomplete in (log.split("\n", 1)[1], log.replace("base.eliminate", "base.explicit")):
            with self.assertRaises(ValueError):
                check_cases(incomplete, cases)

    @patch.dict("os.environ", GITHUB_STEP_SUMMARY="")
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_nonzero_exit_after_passing_group(self, output):
        cmd = [sys.executable, "-c", "print('Test Summary: | Pass Total Time\\nx | 1 1 0.1s'); exit(1)"]
        with self.assertRaises(subprocess.CalledProcessError):
            run("fixture", cmd)
        self.assertIn("fixture failed", output.getvalue())
