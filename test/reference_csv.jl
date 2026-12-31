# A prepared directory lets the Julia tests replay independent results offline.
function with_reference_csv(read_reference, generator, filename)
    if haskey(ENV, "CHEMMECHSIM_REFERENCE_DIR")
        file = joinpath(ENV["CHEMMECHSIM_REFERENCE_DIR"], filename)
        isfile(file) || error("Missing $file. Prepare the reference or unset CHEMMECHSIM_REFERENCE_DIR.")
        return read_reference(file)
    end
    mktempdir() do dir
        file = joinpath(dir, filename)
        python = get(ENV, "PYTHON", "python3")
        run(`$python $generator --output $file`)
        read_reference(file)
    end
end
