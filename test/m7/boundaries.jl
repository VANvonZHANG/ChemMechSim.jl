module M7Boundaries
using ChemMechSim, Test

const data = joinpath(@__DIR__,"data")
const ozone = joinpath(data,"ozone.yaml")
const raw = read(ozone,String)

@testset "legacy separators and charged species" begin
    for text in ("A+ B","A +B","A+B","A + B")
        @test ChemMechSim._parse_terms(text,["A","B"]) == Dict("A"=>1.,"B"=>1.)
    end
    @test ChemMechSim._parse_terms("A+ + B",["A+","B"]) == Dict("A+"=>1.,"B"=>1.)
    @test ChemMechSim._parse_terms("B + A+ ",["A+","B"]) == Dict("A+"=>1.,"B"=>1.)
end

function fixture(f,text)
    mktempdir() do dir
        file = joinpath(dir,"test.yaml")
        write(file,text)
        f(file)
    end
end

function failure(f)
    try
        f()
    catch e
        return sprint(showerror,e)
    end
    error("expected an error")
end

@testset "C14 adjacency and selected physics" begin
    link = ChemMechSim.PhaseConnection("film",["solid"],"fixture")
    @test link.adjacent == ["solid"]
    @test isnothing(ChemMechSim._check_references(["solid","film"],[link]))
    @test occursin("unknown phase solid",failure(() -> ChemMechSim._check_references(["film"],[link])))
    @test occursin("ideal-surface",failure(() -> ChemMechSim._check_physics(
        Dict("film"=>"ideal-surface","solid"=>"fixed-stoichiometry"),[link])))
    text = replace(raw,"- name: carbon"=>"""
    - name: solid
      thermo: fixed-stoichiometry
      species: [V]
    - name: carbon""", "adjacent-phases: [gas]"=>"adjacent-phases: [gas, solid]")
    fixture(text) do file
        @test phases(load_mechanism(file;phase="gas")) == ["gas"]
        msg = failure(() -> load_mechanism(file;phase="carbon"))
        @test all(x -> occursin(x,msg),("fixed-stoichiometry","solid","carbon",file))
    end
    fixture(replace(raw, "adjacent-phases: [gas]"=>"adjacent-phases: [absent]")) do file
        @test occursin("unknown phase absent",failure(() -> load_mechanism(file)))
        @test length(load_mechanism(file;phase="gas").species) == 2
    end
    fixture(replace(raw, "adjacent-phases: [gas]"=>"adjacent-phases: [oxide]")) do file
        @test occursin("cycle",failure(() -> load_mechanism(file)))
    end
    fixture(replace(raw, "- name: carbon"=>"- name: extra\n  thermo: ideal-gas\n  species: [O3, O2]\n- name: carbon")) do file
        @test occursin("Select phase",failure(() -> load_mechanism(file)))
        @test phases(load_mechanism(file;phase="carbon")) == ["gas","carbon"]
    end
end

@testset "CT9 invalid references, rates and definitions" begin
    variants = [
        ("oxide-species: [V, O3X, OX]","missing.yaml/species: all","missing.yaml"),
        ("O3 + V <=> O3X","O3 + Z <=> O3X","unknown species"),
        ("O3 + V <=> O3X","O3 + V <=> OX","unbalanced composition"),
        ("O3 + V <=> O3X","O3 + 2 V <=> O3X","unbalanced sites"),
        ("sticking-Arrhenius","custom","type"),
        ("model: constant-cp","model: mystery","mystery"),
        ("quantity: mol","quantity: molez","molez"),
        ("2.0e-5","2.0e-5 kg","kg"),
        ("sticking-species: O3","sticking-species: O2","sticking-species"),
        ("sticking-species: O3","sticking-species: O3\n  orders: {V: 1}","reversible"),
        ("orders: {O3X: 1.25}","orders: {O3X: -0.1}","orders"),
        ("orders: {O3X: 1.25}","orders: {OX: 1}","nonreactant"),
        ("duplicate: true","duplicate: false","duplicate"),
        ("Motz-Wise: false","unknown-rate: true","unknown-rate"),
        ("O3X: {a: 0.2","BAD: {a: 0.2","BAD"),
        ("species: [O3, O2]","species: [O3, O2, V]","undeclared elements"),
        ("O3X: {a: 0.2","O3X: {wrong: 0.2","coverage-dependencies"),
    ]
    for (from,to,needle) in variants
        fixture(replace(raw,from=>to)) do file
            msg = failure(() -> load_mechanism(file))
            @test occursin(needle,msg) && occursin(file,msg)
        end
    end
    @test_throws ArgumentError load_mechanism(ozone;vacancies=Dict("carbon"=>"unknown"))
    @test_throws ArgumentError load_mechanism(joinpath(data,"thermo.yaml");vacancies=Dict("film"=>"D"))
    air = joinpath(data,"air.yaml")
    carbon = joinpath(data,"carbon.yaml")
    @test phases(load_mechanism(air,carbon,carbon)) == ["gas","carbon"]
    @test phases(load_mechanism(carbon)) == ["gas","carbon"]
    @test phases(load_mechanism(carbon;phase="gas")) == ["gas"]
    @test load_mechanism(carbon).phase_models == Dict("gas"=>"ideal-gas","carbon"=>"ideal-surface")
    fixture(replace(raw,"0.05, b"=>"0.06, b")) do file
        @test occursin("conflicting gas",failure(() -> load_mechanism(air,file)))
    end
    fixture(replace(raw,"142 kJ/mol"=>"141 kJ/mol")) do file
        @test occursin("conflicting gas",failure(() -> load_mechanism(air,file)))
    end
    fixture(replace(raw,"0.05, b"=>"0.05 m^3/mol/s, b")) do file
        @test load_mechanism(air,file).reactions[1].kinetics.A == 0.05
    end
    fixture(replace(raw,"- equation: 2 O3"=>"- units: {length: cm}\n- equation: 2 O3", "0.05, b"=>"50000, b")) do file
        @test load_mechanism(file).reactions[1].kinetics.A ≈ 0.05
    end
    fixture(replace(raw,"- equation: 2 O3"=>"- equation: 2 O3", "rate-constant: {A: 0.05,"=>
        "units: {length: cm}\n  rate-constant: {A: 50000,")) do file
        @test load_mechanism(file).reactions[1].kinetics.A ≈ 0.05
    end
end
end

module M7Selection
using Test, ChemMechSim
using ..M7Boundaries: fixture, raw, data, failure

@testset "CT9 section units, declared names and gas fields" begin
    fixture(replace(raw,"phases:\n"=>"phases:\n- units: {length: cm}\n")) do file
        @test load_mechanism(file).surfaces["carbon"].site_density ≈ 0.2
    end
    for name in ("M","1-V","*")
        text = replace(raw, r"\bV\b" => name)
        text = replace(text, "[$name,"=>"['$name',", "name: $name\n"=>"name: '$name'\n", "{$name:"=>"{'$name':")
        fixture(text) do file
            m = load_mechanism(file)
            @test first(species(m;phase="carbon")).name == name
            @test length(reactions(m;phase="carbon")) == 4
        end
    end
    for (from,to,err) in (
        ("2 O3 => 3 O2","2 O3 => 3 O2\n  efficiencies: {O3: 1}","efficiencies"),
        ("0.05, b","-0.05, b","negative A"),
        ("carbon-reactions:\n- equation","- equation: 2 O3 => 3 O2\n  rate-constant: {A: 0.05, b: 0, Ea: 0}\ncarbon-reactions:\n- equation","duplicate"))
        fixture(replace(raw, from=>to)) do file
            @test occursin(err, failure(() -> load_mechanism(file)))
        end
    end
    fixture(read(joinpath(data,"external.yaml"),String)) do file
        @test length(load_mechanism(file;data_dirs=data).surfaces) == 2
    end
    m = load_mechanism(joinpath(data,"thermo.yaml");phase="gas")
    r = BatchReactor(m)
    @test initial_state(r;Y=Dict(:He=>0.5,:H2=>0.5))["He"] ≈ 8.632844866375553 rtol=1e-12
end
end
