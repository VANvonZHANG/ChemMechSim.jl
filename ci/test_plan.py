import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from plan import check, select


class PlanTests(unittest.TestCase):
    def test_selections(self):
        cases = [
            (["README.md", "README.zh-CN.md", "CHANGELOG.md", "docs/src/assets/a.png"], "docs"),
            (["docs/src/index.md", "test/test_api.jl"], "fast"),
            (["src/bulk_inputs.jl"], "fast bulk mol"),
            (["src/catalyst_interop.jl"], "fast mol catalyst"),
            (["src/lowering/param_vjp.jl"], "fast mol ad"),
            (["src/interfaces/assembly.jl"], "fast bulk mol surface"),
            (["src/bulk_geometry.jl"], "fast bulk mol surface"),
            (["src/bulk_reactor.jl", "src/lowering/param_vjp.jl"], "fast bulk mol ad"),
            (["test/interfaces/wall.jl"], "fast surface"),
            (["test/test_bulk_pressure.jl"], "fast bulk"),
            (["test/test_gri30.jl"], "full"),
            ([], "full"),
        ]
        for files, linux in cases:
            with self.subTest(files=files):
                result = select(files)
                self.assertEqual(result["linux"], linux)
                if linux in ("docs", "full"):
                    self.assertEqual(result["macos"], linux)
                else:
                    self.assertEqual(result["macos"], "fast bulk" if "bulk" in linux else "compat")
                self.assertEqual(result["cantera"], "true" if linux == "full" or "surface" in linux else "false")

    def test_macos_volume_regression(self):
        from suites import batches

        for path in ("src/bulk_reactor.jl", "src/interfaces/problem.jl", "test/test_bulk_volumes.jl"):
            with self.subTest(path=path):
                plan = select([path])
                for platform in ("linux", "macos"):
                    files = [file for batch in batches(plan[platform]) for file in batch]
                    self.assertIn("test_bulk_volumes.jl", files)

    def test_one_unknown_or_shared_path_requires_full(self):
        for path in ("src/api.jl", "src/bulk_kinetics.jl", "src/interfaces/phases.jl",
                     "src/interfaces/new.jl", "src/io/cantera_yaml.jl", "src/lowering/core.jl",
                     "Project.toml", "docs/Project.toml", "docs/make.jl", "ci/plan.py",
                     ".github/workflows/CI.yml", "test/helpers.jl", "unknown\nlinux=docs"):
            with self.subTest(path=path):
                self.assertEqual(select(["README.md", "src/bulk_inputs.jl", path])["linux"], "full")

    def test_shallow_merge(self):
        script = Path(__file__).with_name("plan.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "source"

            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.org",
                     "-c", "commit.gpgsign=false", *args], cwd=repo, text=True
                ).strip()

            def schedule(event, base, head, before="", ref="refs/heads/main"):
                env = dict(os.environ, GITHUB_EVENT_NAME=event, BASE_SHA=base, HEAD_SHA=head,
                           BEFORE_SHA=before, GITHUB_REF=ref,
                           GITHUB_OUTPUT=str(root / "output"), GITHUB_STEP_SUMMARY=str(root / "summary"))
                (root / "output").write_text("")
                subprocess.run([sys.executable, script], cwd=checkout, env=env,
                               check=True, stdout=subprocess.PIPE)
                return dict(line.split("=", 1) for line in (root / "output").read_text().splitlines())

            repo.mkdir()
            git("init", "-q", "-b", "main")
            (repo / "README.md").write_text("old")
            git("add", ".")
            git("commit", "-qm", "base")
            for change, expected in (("modify", "docs"), ("rename", "full"), ("delete", "full"),
                                     ("code", "fast bulk mol"), ("add", "docs")):
                base = git("rev-parse", "HEAD")
                git("switch", "-qc", change)
                if change == "modify":
                    (repo / "README.md").write_text("changed")
                elif change == "rename":
                    git("mv", "README.md", "README.zh-CN.md")
                elif change == "delete":
                    git("rm", "-q", "README.zh-CN.md")
                elif change == "code":
                    (repo / "src").mkdir()
                    (repo / "src/bulk_inputs.jl").touch()
                else:
                    (repo / "README.md").write_text("new")
                git("add", ".")
                git("commit", "-qm", change)
                head = git("rev-parse", "HEAD")
                git("switch", "-q", "main")
                git("merge", "-q", "--no-ff", "-m", "merge", change)
                checkout = root / change
                git("clone", "-q", "--depth=2", repo.as_uri(), str(checkout))
                self.assertEqual(schedule("pull_request", base, head)["linux"], expected)
                self.assertEqual(schedule("push", base, head, base)["linux"],
                                 "docs" if expected == "docs" else "full")
            self.assertEqual(schedule("push", base, head, base, "refs/heads/master")["linux"], "docs")
            self.assertEqual(schedule("push", base, head, base, "refs/tags/v2")["linux"], "full")
            self.assertEqual(schedule("push", base, head, head)["linux"], "full")
            for event in ("push", "schedule", "workflow_dispatch", "merge_group"):
                self.assertEqual(schedule(event, base, head)["linux"], "full")
            for refs in (("", head), (head, base), (base, "0" * 40)):
                self.assertEqual(schedule("pull_request", *refs)["linux"], "full")

    def test_gate(self):
        for path, test, platinum in (("README.md", "skipped", "skipped"),
                                     ("test/test_units.jl", "success", "skipped"),
                                     ("src/interfaces/rates.jl", "success", "success"),
                                     ("Project.toml", "success", "success")):
            outputs = select([path])
            needs = {"plan": {"result": "success", "outputs": outputs},
                     "test": {"result": test}, "platinum": {"result": platinum}}
            check(needs)
            for job in needs:
                for result in {"success", "skipped", "failure", "cancelled"} - {needs[job]["result"]}:
                    with self.subTest(path=path, job=job, result=result), self.assertRaises(ValueError):
                        check({**needs, job: {**needs[job], "result": result}})
            for key in outputs:
                with self.subTest(path=path, key=key), self.assertRaises(ValueError):
                    check({**needs, "plan": {"result": "success", "outputs": {**outputs, key: ""}}})
