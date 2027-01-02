# Pkg also passes -L to its cache probe and precompile workers.
if !Base.generating_output()
    function expected_groups(node)
        node isa Expr || return
        if node.head == :macrocall && node.args[1] in (Symbol("@testset"), :(Test.var"@testset"))
            name = node.args[3]
            name isa String || error("Expected a literal outer @testset name at $(node.args[2])")
            println(stderr, "Expected group ", name)
        else
            foreach(expected_groups, node.args)
        end
    end

    function timed_include(file::String)
        file in ARGS || return
        path = joinpath(@__DIR__, "..", "test", file)
        expected_groups(Meta.parseall(read(path, String); filename=path))
        invoke(timed_include, Tuple{Any}, file)
        flush(stdout)
        if file == "helpers.jl"
            Base.invokelatest() do
                source = realpath(joinpath(@__DIR__, "..", "src", "ChemMechSim.jl"))
                realpath(pathof(ChemMechSim)) == source || error("Expected to load $source")
                @info "Test environment" VERSION Base.active_project() pathof(ChemMechSim) pkgversion(ChemMechSim)
            end
        end
        println(stderr, "Completed test/", file)
        flush(stderr)
    end
end
