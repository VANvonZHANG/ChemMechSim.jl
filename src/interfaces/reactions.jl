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

function _totals(id, side, families)
    totals = Dict{Union{String,Symbol},Float64}(:charge=>0.0, :sites=>0.0)
    for (ref, ν) in side
        atoms = isnothing(families) ? _elements(ref) :
            (String(name) => weights[ref] for (name, weights) in families)
        !isnothing(families) || ref isa Vacancy || !isempty(atoms) ||
            (ref isa Adsorbate && !isnothing(ref.phase.definition)) ||
            throw(ArgumentError("$id has no element data for $(_id(ref))"))
        for (atom, count) in atoms
            totals[atom] = get(totals, atom, 0.0) + ν * count
        end
        totals[:charge] += ν * _charge(ref)
        totals[:sites] += ν * _sites(ref)
    end
    return totals
end

function _check_balance(id, lhs, rhs, families)
    inputs, outputs = _totals(id, lhs, families), _totals(id, rhs, families)
    for key in union(keys(inputs), keys(outputs))
        a, b = get(inputs, key, 0.0), get(outputs, key, 0.0)
        isfinite(a) && isapprox(a, b; rtol=1e-12) ||
            throw(ArgumentError("$id does not conserve $key (input $a, output $b)"))
    end
end

struct LumpedBalance
    reason::String
    families::Dict{Symbol,Dict{SpeciesRef,Float64}}
    external::Union{Nothing,Dict{Symbol,Float64}}
end

function _balance(id, lhs, rhs, balance, families, external, reason)
    if balance === :strict
        isnothing(families) && isnothing(external) && isnothing(reason) ||
            throw(ArgumentError("$id family or external accounting requires balance=:lumped"))
        _check_balance(id, lhs, rhs, nothing)
        return nothing
    end
    balance === :lumped && reason isa AbstractString && !isempty(strip(reason)) ||
        throw(ArgumentError("$id balance=:lumped needs a reason"))
    families isa AbstractDict ||
        throw(ArgumentError("$id declare conserved families or pass Dict() for unverified composition"))
    refs = union(keys(lhs), keys(rhs))
    for (name, weights) in families
        keys(weights) == refs && any(>(0), values(weights)) &&
            all(x -> isfinite(x) && x >= 0, values(weights)) ||
            throw(ArgumentError("$id $name needs nonnegative weights for all species"))
    end
    isnothing(external) || all(isfinite, values(external)) ||
        throw(ArgumentError("$id nonfinite external stoichiometry"))
    ledger = LumpedBalance(reason, families, external)
    _check_balance(id, lhs, rhs, ledger.families)
    return ledger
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

function _check_law(id, law::DirectHit, reactants)
    length(reactants) == 2 && get(reactants, law.gas, 0.0) == 1 &&
        get(reactants, law.target, 0.0) == 1 ||
        throw(ArgumentError("$id DirectHit requires one incident gas and one target"))
end

function _reaction_orders(id, law, lhs, orders)
    if !(law isa Union{SurfaceMassAction,Sticking,DirectHit})
        isnothing(orders) || throw(ArgumentError("$id $(nameof(typeof(law))) cannot take extra orders"))
        return law isa Coefficient ? law.orders : Dict{SpeciesRef,Float64}()
    end
    powers = copy(lhs)
    if !isnothing(orders)
        overrides = _orders(id, orders)
        issubset(keys(overrides), keys(lhs)) || throw(ArgumentError("$id orders require reactants"))
        merge!(powers, overrides)
    end
    if law isa SurfaceMassAction
        any(r -> r isa Inventory, keys(powers)) &&
            throw(ArgumentError("$id SurfaceMassAction expects gas or site reactants"))
        _prefactor(law, powers, id)
    else
        powers[law.gas] == 1 && powers[_target(law, lhs)] > 0 ||
            throw(ArgumentError("$id collision orders require first-order gas and positive site order"))
    end
    return powers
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
    orders::Dict{SpeciesRef,Float64}
    branch_weight::Union{Nothing,Float64}
    ledger::Union{Nothing,LumpedBalance}

    function InterfaceReaction(id::Symbol, reactants, products, law::InterfaceRate;
                               source_id=id, path_id=id, orders=nothing, branch_weight=nothing,
                               balance=:strict, families=nothing, external=nothing, reason=nothing)
        lhs = _stoichiometry(id, reactants)
        net = _stoichiometry(id, products)
        ledger = _balance(id, lhs, net, balance, families, external, reason)
        _check_law(id, law, lhs)
        powers = _reaction_orders(id, law, lhs, orders)
        if !isnothing(branch_weight)
            law isa Uptake || throw(ArgumentError("$id branch_weight requires Uptake"))
            branch_weight = _probability(branch_weight, "$id branch_weight")
        end
        if law isa Uptake && haskey(net, law.gas)
            throw(ArgumentError("$id Uptake cannot return the captured gas as a product"))
        end
        for (ref, ν) in lhs
            net[ref] = get(net, ref, 0.0) - ν
        end
        rate_basis(law) in (:area, :volume) || throw(ArgumentError("$id unknown rate basis"))
        new(id, source_id, path_id, lhs, net, law, powers, branch_weight, ledger)
    end
end

_weight(rx) = something(rx.branch_weight, 1.0)

function _check_paths(id, reactions)
    paths = Dict{Symbol,InterfaceReaction}()
    weights = Dict{Symbol,Float64}()
    unconditional = Dict{GasRef,Float64}()
    conditional = Dict{GasRef,Dict{SurfaceRef,Float64}}()
    for rx in reactions
        path, law = rx.path_id, rx.law
        first_rx = get!(paths, path, rx)
        if first_rx !== rx && (isnothing(first_rx.branch_weight) ||
                               isnothing(rx.branch_weight) || first_rx.law != law)
            throw(ArgumentError("$id path $path claimed by $(first_rx.source_id) and $(rx.source_id)"))
        end
        weights[path] = get(weights, path, 0.0) + _weight(rx)
        law isa Union{Uptake,Sticking,DirectHit} || continue
        law isa Uptake && law.capture isa Velocity && continue
        gas = law.gas
        _mass(gas)
        p = law isa Uptake ? law.capture.value * _weight(rx) : law.probability
        bounds = get!(conditional, gas, Dict{SurfaceRef,Float64}())
        if law isa Uptake || rx.orders[_target(law, rx.reactants)] < 1
            unconditional[gas] = get(unconditional, gas, 0.0) + p
        else
            site = _target(law, rx.reactants)
            bounds[site] = get(bounds, site, 0.0) + p
        end
        # The fractions of distinct site species sum to one.
        get(unconditional, gas, 0.0) + maximum(values(bounds); init=0.0) <= 1 + 8eps() ||
            throw(ArgumentError("$(rx.id) exceeds collision probability 1"))
    end
    for (path, total) in weights
        isapprox(total, 1.0; rtol=1e-12) ||
            throw(ArgumentError("$id path $path branch weights must sum to one"))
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

    function Interface(id::Symbol; adjacent, surface=nothing, reactions, species=())
        gases = filter(x -> x isa GasPhase, adjacent)
        baths = Bath[x for x in adjacent if x isa Bath]
        length(gases) == 1 && length(baths) + 1 == length(adjacent) ||
            throw(ArgumentError("$id requires one gas phase and optional fixed baths"))
        air = only(gases)
        all(b -> b.gas.phase === air, baths) && allunique(b.id for b in baths) ||
            throw(ArgumentError("$id invalid or duplicate bath"))
        imported = !isnothing(surface) && !isnothing(surface.definition)
        isempty(reactions) && !imported && throw(ArgumentError("$id has no reactions"))
        allunique(rx.id for rx in reactions) || throw(ArgumentError("$id duplicate step id"))
        _check_paths(id, reactions)
        refs = SpeciesRef[]
        surface === nothing || imported || push!(refs, Vacancy(surface))
        for ref in species
            ref isa LocalRef || throw(ArgumentError("$id species must be local"))
            _check_ref(ref, air, baths, surface, id)
            push!(refs, ref)
        end
        for rx in reactions
            law = rx.law
            for ref in Iterators.flatten((keys(rx.net), dependencies(law)))
                _check_ref(ref, air, baths, surface, rx.id)
                ref in refs || push!(refs, ref)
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
    radius::Union{Nothing,Float64}
    number_density::Union{Nothing,Float64}
    film::Union{Nothing,GasFilm}

    function InterfaceInstance(id::Symbol, interface::Interface; area_per_volume=nothing,
                               radius=nothing, number_density=nothing, film=nothing)
        if !isnothing(number_density)
            isnothing(area_per_volume) || throw(ArgumentError("$id duplicate area definition"))
            isnothing(radius) && throw(ArgumentError("$id number_density requires radius"))
            radius = _positive(radius, u"m", "$id radius")
            number_density = _nonnegative(number_density, u"m^-3", "$id number_density")
            area_per_volume = 4π * radius^2 * number_density
        elseif !isnothing(radius)
            throw(ArgumentError("$id radius requires number_density"))
        elseif isnothing(area_per_volume)
            all(rx -> rate_basis(rx.law) === :volume, interface.reactions) ||
                throw(ArgumentError("$id missing area_per_volume"))
            area_per_volume = 0.0
        end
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
        new(id, interface, area, radius, number_density, film)
    end
end
