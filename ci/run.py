import html
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from suites import CANTERA, ROOT, batches


def sample_rss(process):
    peak = 0
    while process.poll() is None:
        rows = subprocess.check_output(["ps", "-axo", "pgid=,rss="], text=True)
        rss = sum(int(kib) for pgid, kib in map(str.split, rows.splitlines())
                  if int(pgid) == process.pid)
        peak = max(peak, rss)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    return peak / 1024**2


def summaries(log):
    for match in re.finditer(r"^Test Summary:\s*\|([^\n]+)\n(.+)\|([^\n]+)$", log, re.M):
        header, title, row = match.groups()
        counts = dict(zip(header.split(), row.split(), strict=True))
        yield title.strip(), counts


def check_cases(log, cases):
    expected = []
    for name, case in sorted(cases.items()):
        test = case["test"]
        expected.append((f"{name}.explicit", test))
        if test == "CT4":
            expected.append((f"{name}.eliminate", test))
    if re.findall(r"^M7 case (\S+) (\S+)", log, re.M) != expected:
        raise ValueError("Cantera cases disagree with the mechanism inventory")


def verify(log, files, rows, label=None):
    names = [name for name, _ in rows]
    if not names or log.count("Test Summary:") != len(names):
        raise ValueError("Missing or unreadable Julia test summaries")
    if any(int(c.get("Pass", 0)) != int(c["Total"]) or int(c["Total"]) == 0 for _, c in rows):
        raise ValueError("Incomplete Julia test group")
    if not files:
        if names != CANTERA[label]:
            raise ValueError(f"Unexpected Cantera groups for {label}: {names}")
        if label == "m7/compare.jl":
            from ruamel.yaml import YAML

            cases = YAML(typ="safe").load(ROOT / "examples/mechanism/interfaces/cases.yaml")["cases"]
            check_cases(log, cases)
        return
    for marker in ("Running", "Elapsed", "Completed"):
        observed = re.findall(rf"^{marker} test/(\S+)", log, re.M)
        if observed != files:
            raise ValueError(f"{marker} file sequence disagrees with plan: {observed}")
    expected = re.findall(r"^Expected group (.*)$", log, re.M)
    if names != expected:
        raise ValueError("Reported test groups differ from the outer @testsets in the selected files")


def run(label, cmd, files=()):
    start = time.monotonic()
    print(f"Running {label}", flush=True)
    with (
        subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", start_new_session=True) as proc,
        ThreadPoolExecutor(1) as pool,
    ):
        peak = pool.submit(sample_rss, proc)
        output = []
        for line in proc.stdout:
            print(line, end="", flush=True)
            output.append(line)
        status = proc.wait()
    log = "".join(output)
    rows = []
    result = "failed"
    try:
        rows.extend(summaries(log))
        if status:
            raise subprocess.CalledProcessError(status, cmd)
        verify(log, files, rows, label)
        result = "passed"
    finally:
        elapsed = time.monotonic() - start
        passed = sum(int(c.get("Pass", 0)) for _, c in rows)
        failed = sum(int(c.get("Fail", 0)) + int(c.get("Error", 0)) for _, c in rows)
        stats = (f"{label} {result} in {elapsed:.1f} s. Peak process group RSS "
                 f"{peak.result():.2f} GiB (2 s samples). Reported {passed} passes and "
                 f"{failed} failures or errors in {len(rows)} test group(s).")
        print(stats)
        if path := os.getenv("GITHUB_STEP_SUMMARY"):
            with open(path, "a") as out:
                print(f"### {stats}\n", file=out)
                print(os.getenv("CI_REASON", ""), file=out)
                for title, lines in [
                    ("Files", re.findall(r"^Elapsed (.+)$", log, re.M)),
                    ("Test groups", [f"{c['Time']:>10}  {name}" for name, c in rows]),
                ]:
                    if lines:
                        print(f"\n<details><summary>{title}</summary>\n<pre>", file=out)
                        print(html.escape("\n".join(lines)), file=out)
                        print("</pre></details>", file=out)


if __name__ == "__main__":
    selection = " ".join(sys.argv[1:])
    julia = ["julia", "--startup-file=no", "--color=no"]
    if selection == "cantera":
        for file in CANTERA:
            run(file, [*julia, "--project=test/platinum", f"test/{file}"])
    else:
        plan = batches(selection)
        run(selection, [*julia, "--project=.", "ci/run.jl", *map(",".join, plan)],
            [file for batch in plan for file in batch])
