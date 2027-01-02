import json
import os
import subprocess
import sys

from suites import groups


SOURCE = {
    "src/bulk_inputs.jl": {"bulk", "mol"},
    "src/bulk_consistency.jl": {"bulk", "mol"},
    "src/bulk_reactor.jl": {"bulk", "mol"},
    "src/bulk_geometry.jl": {"bulk", "mol", "surface"},
    "src/catalyst_interop.jl": {"catalyst", "mol"},
    "src/lowering/param_vjp.jl": {"ad", "mol"},
    **{f"src/interfaces/{name}.jl": {"surface", "bulk", "mol"} for name in (
        "assembly", "cantera", "diagnostics", "mass_action", "problem", "rates", "reactions"
    )},
}
DOCS = {"README.md", "README.zh-CN.md", "CHANGELOG.md"}
DOC_EXTENSIONS = (".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")
SUITES = ("fast", "bulk", "mol", "catalyst", "ad", "surface")


def changed_paths(base, *, pr):
    try:
        parents = subprocess.check_output(["git", "show", "-s", "--format=%P", "HEAD"], text=True).split()
        if parents[:1] != [base] or (pr and parents[1:] != [os.getenv("HEAD_SHA")]):
            return []
        diff = subprocess.check_output([
            "git", "diff", "--name-status", "--no-renames", "--ignore-submodules=none",
            "-z", base, "HEAD", "--"
        ]).decode()
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError):
        return []
    fields = diff.split("\0")
    if fields.pop() or len(fields) % 2 or any(s not in ("A", "M") for s in fields[::2]):
        return []
    paths = fields[1::2]
    if any(os.path.islink(p) or not os.path.isfile(p) for p in paths):
        return []
    return paths


def outputs(linux, reason):
    macos = linux if linux in ("docs", "full") else "compat"
    if "bulk" in linux.split():
        macos = "fast bulk"
    return {
        "linux": linux,
        "macos": macos,
        "cantera": "true" if linux == "full" or "surface" in linux.split() else "false",
        "reason": reason,
    }


def select(paths):
    if not paths:
        return outputs("full", "Empty or unavailable diff, deletion, rename, or type change")
    tests = {
        f"test/{path}": {name}
        for name, files in groups().items() if name in SUITES
        for path in files
    }
    selected = set()
    for path in paths:
        if path in DOCS or (path.startswith("docs/src/") and path.endswith(DOC_EXTENSIONS)):
            continue
        required = SOURCE.get(path) or tests.get(path)
        if not required:
            return outputs("full", "Shared or unclassified change")
        selected.update(required)
    if not selected:
        return outputs("docs", "Only documentation changed")
    selected.add("fast")
    return outputs(" ".join(s for s in SUITES if s in selected), "Changes match audited modules or tests")


def schedule():
    event = os.getenv("GITHUB_EVENT_NAME")
    if event == "pull_request":
        return select(changed_paths(os.getenv("BASE_SHA"), pr=True))
    if event == "push" and os.getenv("GITHUB_REF") in ("refs/heads/main", "refs/heads/master"):
        result = select(changed_paths(os.getenv("BEFORE_SHA"), pr=False))
        if result["linux"] == "docs":
            return result
    return outputs("full", "Full regression outside pull requests")


def check(needs):
    plan = needs["plan"]
    if plan["result"] != "success":
        raise ValueError("The test plan did not succeed")
    result = plan["outputs"]
    linux = result.get("linux", "")
    reason = result.get("reason")
    if linux not in ("full", "docs"):
        names = linux.split()
        if "fast" not in names or linux != " ".join(s for s in SUITES if s in names):
            raise ValueError("Invalid Linux suites")
    if not reason or result != outputs(linux, reason):
        raise ValueError("Inconsistent plan outputs")
    for job, required in (("test", linux != "docs"), ("platinum", result["cantera"] == "true")):
        expected = "success" if required else "skipped"
        if needs[job]["result"] != expected:
            raise ValueError(f"{job} was {needs[job]['result']}, expected {expected}")


if __name__ == "__main__":
    if sys.argv[1:] == ["gate"]:
        check(json.loads(os.environ["NEEDS"]))
    elif len(sys.argv) == 1:
        result = schedule()
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            for key, value in result.items():
                print(f"{key}={value}", file=f)
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            print(f"## Test plan\n\n{result['reason']}.\n\n"
                  f"- Linux `{result['linux']}`\n- macOS `{result['macos']}`\n"
                  f"- Independent Cantera `{result['cantera']}`", file=f)
    else:
        sys.exit("Usage: python3 ci/plan.py [gate]")
