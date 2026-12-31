# Adapter for the 24 Pt surface reactions in Cantera 3.2 ptcombust.yaml.
# Only gas mechanism data and polynomial coefficients enter the model.
using ChemMechSim, ChemMechSim.Interfaces, Test, YAML
using SciMLBase: solve, successful_retcode
using Sundials: CVODE_BDF

struct PtReverse{L<:SurfaceMassAction} <: InterfaceRate
    forward::L
    delta::NASA7
    id::Symbol
end

Interfaces.dependencies(law::PtReverse) = dependencies(law.forward)
Interfaces.rate_basis(::PtReverse) = :area
ChemMechSim.needs_T(::PtReverse) = true
Interfaces._reaction_orders(id, law::PtReverse, lhs, orders) =
    Interfaces._reaction_orders(id, law.forward, lhs, orders)

function Interfaces.evaluate(law::PtReverse, view)
    Δg = ChemMechSim._g_over_RT(law.delta, view.temperature, law.id, (; coeff_cache=Dict()))
    return evaluate(law.forward, view) * exp(Δg)
end

function nasa(th)
    @assert th["model"]=="NASA7"
    return ChemMechSim.NASA7(
        Tuple(th["data"][1]), Tuple(th["data"][2]), th["temperature-ranges"]...
    )
end
function parse_side(str, refs)
    side=Dict{ChemMechSim.Interfaces.SpeciesRef,Int}()
    for entry in split(str, " + ")
        fields=split(strip(entry))
        ref=refs[last(fields)]
        side[ref]=get(side, ref, 0)+(length(fields)==1 ? 1 : parse(Int, first(fields)))
    end
    return side
end
const platinum_file = joinpath(@__DIR__, "..", "..", "examples", "mechanism", "ptcombust.yaml")

function assemble(mech, energy_mode)
    a=100.0
    y=YAML.load_file(platinum_file)
    @assert y["units"]==Dict("length"=>"cm", "quantity"=>"mol", "activation-energy"=>"J/mol")
    Γ=y["phases"][2]["site-density"]*1e4
    phase=GasPhase(:gas, mech)
    pt=SurfacePhase(:Pt; site_density=Γ)
    gases=[s.name for s in mech.species]
    surface=String.(y["phases"][2]["species"])
    refs=Dict{String,ChemMechSim.Interfaces.SpeciesRef}(n=>Gas(phase, n) for n in gases)
    gh=Dict{ChemMechSim.Interfaces.SpeciesRef,ChemMechSim.NASA7}()
    for sp in y["species"]
        name=sp["name"]
        atoms=Dict(String(k)=>Int(v) for (k, v) in sp["composition"] if k!="Pt")
        refs[name]=name=="PT(S)" ? Vacancy(pt) : Adsorbate(pt, Symbol(name); elements=atoms)
        gh[refs[name]]=nasa(sp["thermo"])
    end
    steps=InterfaceReaction[]
    for (i, rx) in enumerate(y["reactions"])
        eq=rx["equation"]
        rev=occursin("<=>", eq)
        lhs, rhs=[parse_side(side, refs) for side in split(eq, rev ? " <=> " : " => ")]
        orders=Dict(refs[n]=>v for (n, v) in get(rx, "orders", Dict()))
        if haskey(rx, "sticking-coefficient")
            k=rx["sticking-coefficient"]
            @assert k["b"]==k["Ea"]==0 && !rev
            law=Sticking(only(r for r in keys(lhs) if r isa Gas), k["A"])
        else
            k=rx["rate-constant"]
            cov=get(rx, "coverage-dependencies", Dict())
            @assert all(v["a"]==v["m"]==0 for v in values(cov))
            energy=Dict(refs[n]=>v["E"] for (n, v) in cov)
            law=SurfaceMassAction(
                k["A"]; b=k["b"], Ea=k["Ea"], coverage_energy=energy, length_unit=:cm
            )
        end
        push!(steps, InterfaceReaction(Symbol("F", i), lhs, rhs, law; orders))
        if rev
            # Surface-only 2 <=> 2. Surface standard concentrations cancel.
            @assert sum(values(lhs))==sum(values(rhs))==2 && isempty(orders) && isempty(energy)
            @assert all(x->x.Tmid==1000.0, values(gh))
            function delta(key)
                return ntuple(
                    j->sum(v*getproperty(gh[r], key)[j] for (r, v) in rhs) -
                       sum(v*getproperty(gh[r], key)[j] for (r, v) in lhs),
                    7,
                )
            end
            th=NASA7(delta(:low_coeffs), delta(:high_coeffs), 300.0, 1000.0, 3000.0)
            reverse=PtReverse(law, th, Symbol("PtReverse", i))
            push!(steps, InterfaceReaction(Symbol("R", i), rhs, lhs, reverse))
        end
    end
    @assert (length(gases), length(mech.reactions), length(surface), length(steps))==(
        32, 186, 11, 27
    )
    chem=Interface(:Pt_surf; adjacent=(phase,), surface=pt, reactions=steps)
    inst=InterfaceInstance(:wall, chem; area_per_volume=a)
    model=couple(phase, [inst]; energy=energy_mode, checks=true, site_balance=:eliminate)
    sys=extract_system(model)
    ig=[state_index(sys, n) for n in gases]
    iT=energy_mode===:adiabatic ? state_index(sys, "T") : nothing
    ads=[state_index(model, :wall, refs[n]) for n in surface[2:end]]
    @assert length(unique([ig; ads]))==42
    gasthermo=NASA7[s.thermo for s in mech.species]
    return (; model, iT, gasthermo, refs, ig, ads, gases, surface, cap=a*Γ)
end
