import Pkg

isempty(ARGS) && error("Specify at least one test batch")
latest = any(("GITHUB_HEAD_REF", "GITHUB_BASE_REF", "GITHUB_REF")) do key
    branch = replace(get(ENV, key, ""), r"^refs/heads/" => "")
    startswith(branch, "dependabot/julia") || startswith(branch, "compathelper/")
end

for batch in ARGS
    files = split(batch, ',')
    first(files) == "helpers.jl" && length(files) > 1 || error("Invalid test batch: $batch")
    Pkg.test(;
        test_args=files,
        julia_args=["-L", joinpath(@__DIR__, "select.jl"), "--color=no"],
        force_latest_compatible_version=latest,
        coverage=parse(Bool, get(ENV, "CI_COVERAGE", "false")),
    )
end
