function _stoichiometry(id, side)
    table = Dict{SpeciesRef,Float64}()
    for (ref, ν) in side
        ref isa SpeciesRef || throw(ArgumentError("$id needs a phase-qualified species"))
        haskey(table, ref) && throw(ArgumentError("$id repeats $(_id(ref))"))
        ν isa Real && isfinite(Float64(ν)) && Float64(ν) > 0 ||
            throw(ArgumentError("$id stoichiometry must be finite and positive"))
        table[ref] = ν
    end
    return table
end

function _totals(id, side)
    totals = Dict{Union{String,Symbol},Float64}(:charge=>0.0, :sites=>0.0)
    for (ref, ν) in side
        atoms = _elements(ref)
        ref isa Vacancy || !isempty(atoms) ||
            throw(ArgumentError("$id has no element data for $(_id(ref))"))
        for (atom, count) in atoms
            totals[atom] = get(totals, atom, 0.0) + ν * count
        end
        totals[:charge] += ν * _charge(ref)
        totals[:sites] += ν * _sites(ref)
    end
    return totals
end

function _check_balance(id, lhs, rhs)
    inputs, outputs = _totals(id, lhs), _totals(id, rhs)
    for key in union(keys(inputs), keys(outputs))
        a, b = get(inputs, key, 0.0), get(outputs, key, 0.0)
        isfinite(a) && isapprox(a, b; rtol=1e-12) ||
            throw(ArgumentError("$id does not conserve $key (input $a, output $b)"))
    end
end

function _check_law(id, law::Uptake, reactants)
    length(reactants) == 1 && haskey(reactants, law.gas) ||
        throw(ArgumentError("$id Uptake expects only the captured gas as reactant"))
end

function _check_law(id, law::Sticking, reactants)
    length(reactants) == 2 && get(reactants, law.gas, 0.0) == 1 &&
        any(ref -> ref isa Vacancy, keys(reactants)) ||
        throw(ArgumentError("$id Sticking requires one incident gas and vacant sites"))
end

function _check_law(id, ::Desorption, reactants)
    length(reactants) == 1 && only(keys(reactants)) isa Adsorbate &&
        only(values(reactants)) == 1 ||
        throw(ArgumentError("$id Desorption requires one adsorbate"))
end

_check_law(id, law::InterfaceRate, reactants) = nothing

struct InterfaceReaction
    id::Symbol
    source_id::Symbol
    path_id::Symbol
    reactants::Dict{SpeciesRef,Float64}
    net::Dict{SpeciesRef,Float64}
    law::InterfaceRate

    function InterfaceReaction(id::Symbol, reactants, products, law::InterfaceRate;
                               source_id=id, path_id=id)
        lhs = _stoichiometry(id, reactants)
        net = _stoichiometry(id, products)
        _check_balance(id, lhs, net)
        _check_law(id, law, lhs)
        if law isa Uptake && haskey(net, law.gas)
            throw(ArgumentError("$id Uptake cannot return the captured gas as a product"))
        end
        for (ref, ν) in lhs
            net[ref] = get(net, ref, 0.0) - ν
        end
        rate_basis(law) in (:area, :volume) || throw(ArgumentError("$id unknown rate basis"))
        new(id, source_id, path_id, lhs, net, law)
    end
end

function _check_ref(ref, air, baths, surface, id)
    if ref isa Gas
        ref.phase === air || throw(ArgumentError("$id references a different gas phase"))
    elseif ref isa Bath
        ref in baths || throw(ArgumentError("$id uses undeclared bath $(ref.id)"))
    elseif ref isa SurfaceRef
        ref.phase === surface || throw(ArgumentError("$id references a different surface"))
    elseif !(ref isa Inventory)
        throw(ArgumentError("$id unsupported species reference"))
    end
end

struct Interface
    id::Symbol
    air::GasPhase
    baths::Vector{Bath}
    surface::Union{Nothing,SurfacePhase}
    reactions::Vector{InterfaceReaction}
    refs::Vector{SpeciesRef}

    function Interface(id::Symbol; adjacent, surface=nothing, reactions)
        gases = filter(x -> x isa GasPhase, adjacent)
        baths = Bath[x for x in adjacent if x isa Bath]
        length(gases) == 1 && length(baths) + 1 == length(adjacent) ||
            throw(ArgumentError("$id requires one gas phase and optional fixed baths"))
        air = only(gases)
        all(b -> b.gas.phase === air, baths) && allunique(b.id for b in baths) ||
            throw(ArgumentError("$id invalid or duplicate bath"))
        isempty(reactions) && throw(ArgumentError("$id has no reactions"))
        allunique(rx.id for rx in reactions) || throw(ArgumentError("$id duplicate step id"))
        paths = Dict{Symbol,Symbol}()
        budget = Dict{GasRef,Float64}()
        refs = SpeciesRef[]
        surface === nothing || push!(refs, Vacancy(surface))
        for rx in reactions
            if haskey(paths, rx.path_id)
                throw(ArgumentError("$id path $(rx.path_id) claimed by $(paths[rx.path_id]) and $(rx.source_id)"))
            end
            paths[rx.path_id] = rx.source_id
            law = rx.law
            for ref in Iterators.flatten((keys(rx.net), dependencies(law)))
                _check_ref(ref, air, baths, surface, rx.id)
                ref in refs || push!(refs, ref)
            end
            if law isa Uptake || law isa Sticking
                if law isa Uptake && law.capture isa Velocity
                    continue
                end
                _mass(law.gas)
                p = law isa Sticking ? law.probability : law.capture.value
                budget[law.gas] = get(budget, law.gas, 0.0) + p
                budget[law.gas] <= 1 || throw(ArgumentError("$(rx.id) exceeds collision probability 1"))
            end
        end
        allunique((ref isa SurfaceRef ? :surface : typeof(ref), _id(ref)) for ref in refs) ||
            throw(ArgumentError("$id conflicting definitions for the same species"))
        new(id, air, baths, surface, collect(reactions), refs)
    end
end

struct InterfaceInstance
    id::Symbol
    interface::Interface
    area_per_volume::Float64
    film::Union{Nothing,GasFilm}

    function InterfaceInstance(id::Symbol, interface::Interface; area_per_volume, film=nothing)
        area = _nonnegative(area_per_volume, u"m^-1", "$id area_per_volume")
        if interface.surface !== nothing
            capacity = area * interface.surface.site_density
            capacity > 0 && isfinite(capacity) ||
                throw(ArgumentError("$id fixed site pool needs a positive, finite capacity"))
        end
        if film !== nothing
            film isa GasFilm || throw(ArgumentError("$id film requires GasFilm"))
            for rx in interface.reactions
                rx.law isa Uptake && rx.law.capture isa LocalGamma ||
                    throw(ArgumentError("$(rx.id) GasFilm requires LocalGamma uptake"))
            end
        end
        new(id, interface, area, film)
    end
end
