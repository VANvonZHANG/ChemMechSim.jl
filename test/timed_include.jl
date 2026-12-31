function timed_include(file)
    println(stderr, "Running test/$file")
    flush(stderr)
    start = time_ns()
    try
        include(joinpath(@__DIR__, file))
    finally
        seconds = round((time_ns() - start) / 1e9; digits=3)
        println(stderr, "Elapsed test/$file $seconds s")
        flush(stderr)
    end
end
