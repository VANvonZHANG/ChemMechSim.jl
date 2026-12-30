function _orders(id, entries)
    orders = Dict{SpeciesRef,Float64}()
    for (ref, n) in entries
        ref isa SpeciesRef && !haskey(orders, ref) ||
            throw(ArgumentError("$id orders need unique phase-qualified species"))
        n isa Real && isfinite(Float64(n)) && n >= 0 ||
            throw(ArgumentError("$id invalid order for $(_id(ref))"))
        orders[ref] = n
    end
    return orders
end

"Volume coefficient multiplying the declared inventory concentrations in mol/m³."
struct Coefficient <: InterfaceRate
    k::Float64
    orders::Dict{SpeciesRef,Float64}

    function Coefficient(k, orders)
        powers = _orders(:Coefficient, orders)
        unit = ChemMechSim._k_unit(sum(values(powers)), 0)
        new(_nonnegative(k, unit, "Coefficient k"), powers)
    end
end

dependencies(law::Coefficient) = keys(law.orders)
rate_basis(::Coefficient) = :volume
needs_T(::Coefficient) = false

function _coefficient(law::Coefficient, view)
    unit = ChemMechSim._k_unit(sum(values(law.orders)), 0)
    return rate_parameter(view, :coefficient, law.k, unit)
end

evaluate(law::Coefficient, view) =
    _coefficient(law, view) * prod((view[r]^n for (r, n) in law.orders); init=1.0)

function _energy(value, label)
    x = try
        Float64(canonical(value, ChemUnits.molenergy))
    catch err
        err isa Union{ErrorException,MethodError,InexactError} || rethrow()
        throw(ArgumentError("$label must be a molar energy in J/mol"))
    end
    isfinite(x) || throw(ArgumentError("$label must be finite"))
    return x
end

"Area-based Arrhenius law with linear coverage corrections to the barrier in J/mol."
struct SurfaceMassAction{A} <: InterfaceRate
    A::A
    b::Float64
    Ea::Float64
    coverage_energy::Dict{SurfaceRef,Float64}
    length_scale::Float64
    quantity_scale::Float64

    function SurfaceMassAction(A; b=0.0, Ea=0.0, coverage_energy=Dict(),
                               length_unit=:m, quantity_unit=:mol)
        L = length_unit === :m ? 1.0 : length_unit === :cm ? 0.01 :
            throw(ArgumentError("SurfaceMassAction unknown length_unit $length_unit"))
        Q = quantity_unit === :mol ? 1.0 : quantity_unit === :kmol ? 0.001 :
            quantity_unit in (:molec, :molecule) ? ChemMechSim.N_AVOGADRO :
            throw(ArgumentError("SurfaceMassAction unknown quantity_unit $quantity_unit"))
        (A isa Real || (L == Q == 1)) ||
            throw(ArgumentError("SurfaceMassAction cannot rescale a unit-bearing A"))
        b isa Real && isfinite(Float64(b)) || throw(ArgumentError("invalid SurfaceMassAction b"))
        energy = Dict{SurfaceRef,Float64}()
        for (r, E) in coverage_energy
            r isa SurfaceRef && !haskey(energy, r) ||
                throw(ArgumentError("coverage_energy requires unique site species"))
            energy[r] = _energy(E, "coverage_energy for $(_id(r))")
        end
        new{typeof(A)}(A, b, _energy(Ea, "Ea"), energy, L, Q)
    end
end

dependencies(law::SurfaceMassAction) = keys(law.coverage_energy)
rate_basis(::SurfaceMassAction) = :area
needs_T(law::SurfaceMassAction) =
    !iszero(law.b) || !iszero(law.Ea) || !isempty(law.coverage_energy)

function _prefactor(law::SurfaceMassAction, powers, id)
    ng = sum(n for (r,n) in powers if r isa GasRef; init=0.0)
    ns = sum(n for (r,n) in powers if r isa SurfaceRef; init=0.0)
    unit = u"mol/m^2/s" / ChemUnits.conc^ng / u"mol/m^2"^ns / u"K"^law.b
    A = _nonnegative(law.A, unit, "$id SurfaceMassAction A")
    A *= law.length_scale^(3ng + 2ns - 2) * law.quantity_scale^(ng + ns - 1)
    isfinite(A) || throw(ArgumentError("$id nonfinite converted A"))
    return A, unit
end

function _coefficient(law::SurfaceMassAction, view)
    A, unit = _prefactor(law, view.orders, :rate)
    k = rate_parameter(view, :A, A, unit)
    iszero(law.b) || (k *= view.temperature^law.b)
    if !iszero(law.Ea) || !isempty(law.coverage_energy)
        barrier = rate_parameter(view, :barrier, law.Ea / COLLISION_R, u"K")
        for (ref, E) in law.coverage_energy
            shift = rate_parameter(view, Symbol(:shift_, _id(ref)), E / COLLISION_R, u"K")
            barrier += shift * coverage(view, ref)
        end
        k *= exp(-barrier / view.temperature)
    end
    return k
end

function evaluate(law::SurfaceMassAction, view)
    j = _coefficient(law, view)
    for (ref, n) in view.orders
        c = ref isa SurfaceRef ? surface_density(view, ref) : view[ref]
        j *= c^n
    end
    return j
end
