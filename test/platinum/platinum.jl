# Adapter for the 24 Pt surface reactions in Cantera 3.2 ptcombust.yaml.
# Only gas mechanism data and polynomial coefficients enter the model.
using ChemMechSim, ChemMechSim.Interfaces, Test, YAML
using SciMLBase: ODEProblem, solve, successful_retcode
using Sundials: CVODE_BDF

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
function assemble(mech)
    a=100.0
    y=YAML.load_file("ptcombust.yaml")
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
    diff=ChemMechSim.NASA7[]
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
            push!(
                diff,
                ChemMechSim.NASA7(delta(:low_coeffs), delta(:high_coeffs), 300.0, 1000.0, 3000.0),
            )
            # The reverse prefactor is updated with exp(ΔG°/RT) at each RHS call.
            push!(steps, InterfaceReaction(Symbol("R", i), rhs, lhs, law))
        end
    end
    @assert (length(gases), length(mech.reactions), length(surface), length(steps))==(
        32, 186, 11, 27
    )
    chem=Interface(:Pt_surf; adjacent=(phase,), surface=pt, reactions=steps)
    inst=InterfaceInstance(:wall, chem; area_per_volume=a)
    model=couple(phase, [inst]; checks=true, site_balance=:eliminate)
    rev=[interface_parameter(inst, :A; step_id=Symbol("R", i)) for i in 12:14]
    @assert length(diff)==length(rev)
    ig=[state_index(extract_system(model), n) for n in gases]
    ads=[state_index(model, :wall, refs[n]) for n in surface[2:end]]
    @assert length(unique([ig; ads]))==42
    gasthermo=NASA7[s.thermo for s in mech.species]
    return (; model, rev, diff, gasthermo, refs, ig, ads, gases, surface, cap=a*Γ)
end

function thermal(c, prob, adiabatic)
    base=[prob.ps[k] for k in c.rev]
    (; ig, gasthermo, diff)=c
    function update!(du, u, p, t)
        # 32 gas concentrations, ten adsorbates and one temperature.
        T=u[end]
        prob.ps[:T] = T
        for j in 1:3
            prob.ps[c.rev[j]] = base[j] * exp(ChemMechSim.g_over_RT(diff[j], T))
        end
        prob.f(view(du, 1:42), view(u, 1:42), prob.p, t)
        # Closed adiabatic ideal gas at constant volume. Gas sources include wall terms.
        q=cv=0.0
        for j in eachindex(ig)
            i=ig[j]
            th=gasthermo[j]
            q+=du[i]*(ChemMechSim.h_over_RT(th, T)-1)
            cv+=u[i]*(ChemMechSim.cp_over_R(th, T)-1)
        end
        du[end]=adiabatic ? -T*q/cv : 0.0
        return nothing
    end
    return update!
end
