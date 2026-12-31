# Cantera YAML mechanism parser → Mechanism.
# Depends on: YAML.jl, the data layer (SpeciesData/ReactionData/Mechanism/NASA7/kinetics).
# Entry point: `load_mechanism`.

using YAML
using ..ChemMechSim: SpeciesData, SpeciesID, ReactionData, ReactionMeta,
                     ElementaryArrhenius, ThirdBodyArrhenius,
                     TroeFalloff, LindemannFalloff, TroeParams,
                     Irreversible, ThermoReverse,
                     NASA7, ThermoDatabase, Mechanism, molecular_weight,
                     PlogPoint, PlogRate, N_AVOGADRO

# —— Equation string parser ———————————————————————————————————

"Parse one side of a reaction equation (e.g. \"2 OH + H2O\") into Dict(name=>coeff).
 Negative coefficients are accepted (the KPP/MCM-dialect ensemble-bookkeeping extension,
 e.g. NCAR MM's `1.0 A - 2.0 XAOO`): a whitespace-bounded `-` separates terms exactly
 like `+` does, and each term may carry its own leading sign (`-X`, `-1.0 X`, `- 1.0 X`).
 Species names contain no spaces, so a space-bounded ` - ` can never occur inside a name
 like `C4H5-2` — the separator normalization below cannot split a name. Repeated terms
 accumulate with their signs."
function _parse_terms(s::AbstractString, names=())
    result = Dict{String,Float64}()
    # ` - ` → ` + -`: normalize the spaced-minus separator into an explicit per-term sign,
    # so `B - 1.0 C` and `B + -1.0 C` reach the term regex in the same shape.
    s = replace(s, r"\s-\s" => " + -")
    for term in split(s, r"(?<=\s)\+|(?<=[^\s+])\+(?=\s*[^\s+])")
        term = strip(term)
        isempty(term) && continue
        if term in names
            result[term] = get(result,term,0.) + 1
            continue
        end
        fields = split(term)
        if length(fields) == 2 && last(fields) in names
            mag = tryparse(Float64, first(fields))
            if !isnothing(mag)
                name = last(fields)
                result[name] = get(result,name,0.) + mag
                continue
            end
        end
        m = match(r"^(-)?\s*((?:\d+\.?\d*|\.\d+))?\s*([A-Za-z_*#(\[][A-Za-z0-9_()\[\]\-+*.,#:]*)$", term)
        m === nothing && error("_parse_terms: cannot parse term \"$term\"")
        mag  = isnothing(m.captures[2]) ? 1.0 : parse(Float64, m.captures[2])
        coef = isnothing(m.captures[1]) ? mag : -mag
        name = m.captures[3]
        result[name] = get(result, name, 0.0) + coef
    end
    return result
end

"Parse a Cantera equation string into (reactants, products, reversible, third_body).
 Handles: elementary `A + B <=> C`, irreversible `A => B`, three-body `A + M <=> C + M`,
 falloff `2 OH (+M) <=> H2O2 (+M)`, and negative PRODUCT coefficients
 (`A => B - 1.0 C`, the ensemble-bookkeeping dialect — see `_parse_terms`)."
function _parse_equation(eq::AbstractString, names=(); surface=false)
    s = strip(eq)
    third_body = false
    # falloff (+M) modifier — strip it, flag third_body
    if occursin(r"\(\+\s*M\)", s)
        third_body = true
        s = replace(s, r"\(\+\s*M\)" => "")
    end
    # split reactants / products
    rev = true
    if occursin("<=>", s)
        left, right = split(s, "<=>", limit=2)
    elseif occursin("=>", s)
        rev = false
        left, right = split(s, "=>", limit=2)
    elseif occursin("=", s)
        left, right = split(s, "=", limit=2)
    else
        error("_parse_equation: no reaction arrow in \"$eq\"")
    end
    reactants = _parse_terms(left,names)
    products  = _parse_terms(right,names)
    # Negative stoichiometry is a PRODUCT-side extension. Reactant coefficients must stay
    # positive: the forward rate law is mass-action over the reactants and the A-factor
    # unit conversion uses order = Σν_reactants, so a negative reactant exponent would
    # silently divide by a concentration and corrupt the unit conversion. Fail loudly here.
    any(<(0.0), values(reactants)) &&
        error("_parse_equation: negative reactant coefficient in \"$eq\" " *
              "(negative stoichiometry is supported on the product side only)")
    # three-body + M — remove M from both sides, flag third_body
    if !surface && haskey(reactants, "M")
        third_body = true
        delete!(reactants, "M")
        delete!(products, "M")
    end
    return (reactants=reactants, products=products, reversible=rev, third_body=third_body)
end

# —— Unit conversion context ———————————————————————————————————

struct _UnitCtx
    length_m::Float64        # length unit in meters (cm→0.01, m→1.0)
    ea_J_per_mol::Float64    # activation-energy factor to J/mol (cal/mol→4.184, J/mol→1.0, K→R)
    amount_per_mol::Float64  # declared amount units per mole (mol→1.0, kmol→1e-3, molec→N_A)
    effective_order::Float64 # per-row effective total order (Σ kinetic-order overrides, ν
                             # default) — set by _build_reaction before each parser/handler
                             # dispatch, so nobody downstream recomputes it by hand
end

# 3-arg convenience: file-level callers (the units block) keep working, order unset (0.0).
_UnitCtx(length_m::Float64, ea_J_per_mol::Float64, amount_per_mol::Float64) =
    _UnitCtx(length_m, ea_J_per_mol, amount_per_mol, 0.0)

# 2-arg convenience: callers that only care about length/Ea keep working, amount defaults to mol.
_UnitCtx(length_m::Float64, ea_J_per_mol::Float64) = _UnitCtx(length_m, ea_J_per_mol, 1.0)

"Parse the YAML `units:` block into a conversion context (defaults to SI).
 `activation-energy: K` is the MCM/KPP convention — Ea is already divided by R, so
 exp(-Ea/T) holds directly and the SI factor is R itself (Ea_SI = Ea_K · R).
 `quantity: molec` (also spelled `molecule`) declares A in molecules, not moles — the
 dominant convention in KPP-derived atmospheric mechanisms (MCM, GEOS-Chem fullchem)."
function _parse_units(units_dict::Union{Dict,Nothing}, R=R_GAS)
    units_dict === nothing && return _UnitCtx(1.0, 1.0)
    length_unit = get(units_dict, "length", "m")
    length_m = length_unit == "cm" ? 0.01 :
               length_unit == "m"  ? 1.0  :
               error("_parse_units: unsupported length unit \"$length_unit\"")
    ea_unit = get(units_dict, "activation-energy", "J/mol")
    ea_factor = ea_unit == "cal/mol" ? 4.184 :
                ea_unit == "J/mol"   ? 1.0   :
                ea_unit == "K"       ? R :
                error("_parse_units: unsupported activation-energy unit \"$ea_unit\"")
    amount_unit = get(units_dict, "quantity", "mol")
    amount_per_mol = amount_unit == "mol"     ? 1.0        :
                     amount_unit == "kmol"    ? 1.0e-3     :
                     amount_unit == "molec"   ? N_AVOGADRO :
                     amount_unit == "molecule" ? N_AVOGADRO :
                     error("_parse_units: unsupported quantity unit \"$amount_unit\"")
    return _UnitCtx(length_m, ea_factor, amount_per_mol)
end

"A-factor conversion factor: Cantera → canonical (m-mol-s).
 A_canon = A_cantera × (1/length_m)^(3·(1−order)) × amount_per_mol^(order−1);
 order = reactant stoichiometric sum (incl. the +1 for a third body's [M]).
 The amount factor is 1.0 for `quantity: mol`, so mol-declared mechanisms (GRI30, FFCM2,
 AramcoMech3.0) are numerically unchanged; it is N_A for `quantity: molec`."
_a_factor(ctx::_UnitCtx, order::Real) =
    (1.0 / ctx.length_m)^(3 * (1 - order)) * ctx.amount_per_mol^(order - 1)

"Convert a raw YAML A-factor value to canonical m-mol-s units given reaction order.
 Handler-facing: for use inside rate_type_handlers callbacks, where the ctx is passed
 opaquely."
convert_afactor(A::Real, ctx, order::Real) = A * _a_factor(ctx, order)

"Convert a raw YAML A-factor using the ctx's precomputed effective order.
 `load_mechanism` sets `ctx.effective_order` per row (Σ of the `kinetic-order` overrides,
 ν default) before any parser or handler runs, so handlers stop hand-computing the
 order — the historically omitted-conversion bug class lived exactly there. Equivalent to
 `convert_afactor(A, ctx, ctx.effective_order)`; the 3-arg form remains for handlers
 that genuinely need an explicit order."
convert_afactor(A::Real, ctx) = A * _a_factor(ctx, ctx.effective_order)

"Handler-facing: activation energy from the file's declared unit to J/mol
 (K→R, cal/mol→4.184, J/mol→1.0)."
ea_to_J_per_mol(Ea::Real, ctx) = Ea * ctx.ea_J_per_mol

"Parse a Cantera pressure quantity (e.g. \"0.001 atm\", \"986.9 atm\", or a bare number)
 to Pa. atm ×101325, bar ×1e5, Pa ×1. Default Pa if no unit suffix."
function _parse_pressure(p, ::_UnitCtx)
    p isa Number && return Float64(p)                    # bare number → assume Pa
    s = strip(string(p))
    m = match(r"^\s*([0-9.]+(?:[eE][+-]?[0-9]+)?)\s*(atm|bar|Pa)?\s*$", s)
    m === nothing && error("_parse_pressure: cannot parse \"$s\"")
    val = parse(Float64, m.captures[1])
    unit = m.captures[2]
    return unit == "atm" ? val * ONE_ATM :
           unit == "bar" ? val * 1.0e5 :
           val                                           # Pa (or unspecified → Pa)
end

_parse_thermo(t) = t["model"] == "constant-cp" && all(k -> get(t,k,0)==0, ("cp0","s0","h0")) ?
    nothing : _read_thermo(t, Dict("quantity"=>"mol"), R_GAS)

"Parse the species list. Returns (Vector{SpeciesData}, ThermoDatabase).
 Only species in name_to_id (phase-declared) are kept; others skipped. A species may
 omit `composition`: it then reads as an empty composition (no elements, molecular
 weight 0), exactly like the converter dialect's `composition: {}`."
function _parse_species(species_list, name_to_id::Dict{String,SpeciesID})
    species = SpeciesData[]
    thermo_entries = Dict{String,ThermoModel}()
    for sp_dict in species_list
        name = String(sp_dict["name"])
        haskey(name_to_id, name) || continue
        id = name_to_id[name]
        # `composition` is optional: an omitted key is the empty composition (abstract
        # species of a toy mechanism are not molecules), the same as `composition: {}`.
        comp_raw = get(sp_dict, "composition", nothing)   # Dict{Any,Any} from YAML.jl
        elements = comp_raw === nothing ? Dict{String,Int}() :
                   Dict{String,Int}(String(k) => Int(v) for (k, v) in comp_raw)
        mw = molecular_weight(elements)
        thermo = haskey(sp_dict, "thermo") ? _parse_thermo(sp_dict["thermo"]) : nothing
        if thermo !== nothing
            thermo_entries[name] = thermo
        end
        push!(species, SpeciesData(id=id, name=name, elements=elements,
                                   molecular_weight=mw, thermo=thermo))
    end
    return species, ThermoDatabase(thermo_entries)
end

# —— Reaction parsing (dispatch on `type`) ——————————————————————————

"Convert Dict(name=>coeff) to Dict(SpeciesID=>coeff). Errors on unknown species."
function _names_to_ids(name_coeff::Dict{String,Float64}, name_to_id::Dict{String,SpeciesID})
    out = Dict{SpeciesID,Float64}()
    for (name, coeff) in name_coeff
        haskey(name_to_id, name) ||
            error("load_mechanism: reaction references unknown species \"$name\"")
        out[name_to_id[name]] = coeff
    end
    return out
end

"""Parse efficiencies dict (species name -> α) honoring the row's `default-efficiency`
 (Cantera semantics: unlisted third bodies take this efficiency; the converter emits
 `default-efficiency: 0.0` on catalyst-preservation rows).

 Returns a SPARSE dict (only listed species present) when `default_α == 1.0`, and a
 MATERIALIZED dict (every phase species, unlisted → `default_α`) otherwise. Sparseness
 matters: lowering's `_meff` (src/lowering/kinetics.jl) resolves unlisted species to
 α=1.0 at lower time and memoizes M_eff variables by the RESOLVED α vector, so returning
 the sparse dict when the default is 1.0 preserves that M_eff sharing across reactions.
 Materializing only when `default_α != 1.0` yields resolved α vectors identical to the
 runner-override behavior being adopted here."""
function _parse_efficiencies(eff_dict::Union{Dict,Nothing}, default_α::Float64,
                             name_to_id::Dict{String,SpeciesID})
    out = Dict{SpeciesID,Float64}()
    eff_dict === nothing && default_α == 1.0 && return out
    if eff_dict !== nothing
        for (name, α) in eff_dict
            haskey(name_to_id, String(name)) ||
                error("load_mechanism: efficiency references unknown species \"$name\"")
            out[name_to_id[String(name)]] = Float64(α)
        end
    end
    default_α == 1.0 && return out          # sparse: unlisted species stay absent
    for (name, id) in name_to_id            # materialize: unlisted → default_α
        haskey(out, id) || (out[id] = default_α)
    end
    return out
end

"Build an ElementaryArrhenius from a Cantera rate-constant dict, converting units."
function _arrhenius_from_rc(rc, ctx::_UnitCtx, order::Real)
    A  = convert_afactor(Float64(rc["A"]), ctx, order)
    b  = Float64(rc["b"])
    Ea = Float64(rc["Ea"]) * ctx.ea_J_per_mol
    return ElementaryArrhenius(A, b, Ea)
end

# —— rate-type parsers (uniform registry contract) ————————————————————————————
# Each parser: (rxn_dict, reactants, name_to_id, ctx) -> AbstractKinetics.
# The reaction loop dispatches the YAML `type` string through a Dict merged from
# DEFAULT_RATE_PARSERS and the caller's rate_type_handlers — user entries override
# built-ins. Nothing here knows about any specific non-Cantera dialect.

function _parse_elementary_rc(rxn_dict, reactants, name_to_id, ctx::_UnitCtx)
    # ctx.effective_order: precomputed by _build_reaction (Σ kinetic-order overrides, ν
    # default) — the ONE order source; identical to sum(values(reactants)) when the row
    # carries no `kinetic-order` key.
    return _arrhenius_from_rc(rxn_dict["rate-constant"], ctx, ctx.effective_order)
end

function _parse_three_body_rc(rxn_dict, reactants, name_to_id, ctx::_UnitCtx)
    order = ctx.effective_order + 1                     # +1 for [M]
    base = _arrhenius_from_rc(rxn_dict["rate-constant"], ctx, order)
    # `default-efficiency`: efficiency of unlisted third bodies (Cantera semantics; the
    # converter emits 0.0 on catalyst-preservation rows). Key absent → 1.0 → the
    # historical sparse dict, bit-identically.
    default_α = Float64(get(rxn_dict, "default-efficiency", 1.0))
    eff  = _parse_efficiencies(get(rxn_dict, "efficiencies", nothing), default_α, name_to_id)
    return ThirdBodyArrhenius(base, eff)
end

function _parse_falloff_rc(rxn_dict, reactants, name_to_id, ctx::_UnitCtx)
    base_order = ctx.effective_order                    # excludes (+M)
    high_rate = _arrhenius_from_rc(rxn_dict["high-P-rate-constant"], ctx, base_order)
    low_rate  = _arrhenius_from_rc(rxn_dict["low-P-rate-constant"],  ctx, base_order + 1)
    # `default-efficiency`: efficiency of unlisted third bodies (Cantera semantics; the
    # converter emits 0.0 on catalyst-preservation rows). Key absent → 1.0 → the
    # historical sparse dict, bit-identically.
    default_α = Float64(get(rxn_dict, "default-efficiency", 1.0))
    eff = _parse_efficiencies(get(rxn_dict, "efficiencies", nothing), default_α, name_to_id)
    if haskey(rxn_dict, "Troe")
        t = rxn_dict["Troe"]
        # Cantera {A,T3,T1,T2} -> TroeParams(α=A, T1, T2, T3) — field-aligned, NO reorder (spec T1;
        # lowering.jl _troe_F formula Fcent=(1-α)exp(-T/T3)+α·exp(-T/T1)+exp(-T2/T) confirmed).
        # T2 is optional in Cantera (omitted in e.g. AramcoMech3.0 for some reactions); when
        # absent, exp(-T2/T) → 0, so we use a huge T2 (1e30) to underflow that term to zero.
        T2 = Float64(get(t, "T2", 1e30))
        tp = TroeParams(Float64(t["A"]), Float64(t["T1"]), T2, Float64(t["T3"]))
        return TroeFalloff(low_rate, high_rate, eff, tp)
    else
        return LindemannFalloff(low_rate, high_rate, eff)
    end
end

function _parse_plog_rc(rxn_dict, reactants, name_to_id, ctx::_UnitCtx)
    order = ctx.effective_order
    pts = PlogPoint[]
    for rc in rxn_dict["rate-constants"]
        P_Pa = _parse_pressure(rc["P"], ctx)
        A    = convert_afactor(Float64(rc["A"]), ctx, order)
        b    = Float64(rc["b"])
        Ea   = Float64(rc["Ea"]) * ctx.ea_J_per_mol
        push!(pts, PlogPoint(P_Pa, A, b, Ea))
    end
    sort!(pts, by = p -> p.P)                        # defensive: ensure ascending
    eq = String(rxn_dict["equation"])
    length(pts) >= 2 ||
        error("load_mechanism: PLOG reaction needs ≥2 pressure points; got $(length(pts)) in \"$eq\".")
    length(unique(round.(p.P, sigdigits=12) for p in pts)) >= 2 ||
        error("load_mechanism: PLOG reaction needs ≥2 distinct pressures; all same in \"$eq\".")
    return PlogRate(pts)
end

"The built-in Cantera reaction types, keyed by their YAML `type` string."
const DEFAULT_RATE_PARSERS = Dict{String,Function}(
    "elementary"                   => _parse_elementary_rc,
    "three-body"                   => _parse_three_body_rc,
    "falloff"                      => _parse_falloff_rc,
    "pressure-dependent-Arrhenius" => _parse_plog_rc,
)

"Parse the row-level `kinetic-order` override (P3): a species→apparent-order mapping.
 Only the mapping form exists — the effective total order is ALWAYS the per-species sum
 (override where given, stoichiometric ν otherwise), never stated directly, so N and the
 mass-action powers cannot disagree by construction. All failures are loud
 `load_mechanism:` errors: unsupported on `three-body`/`falloff` rows (the [M]_eff
 factor is not a per-species power), keys must name reactants of the row, values must
 be finite and ≥ 0 (a negative power would divide by a concentration; 0 is legal
 zero-order kinetics — the species leaves the rate law but stays in the ledger).
 An empty mapping is treated as no key."
function _parse_kinetic_order(rxn_dict, rtype::AbstractString,
                              reactants::Dict{SpeciesID,Float64},
                              name_to_id::Dict{String,SpeciesID})
    ko = get(rxn_dict, "kinetic-order", nothing)
    ko === nothing && return Dict{SpeciesID,Float64}()
    eq = String(rxn_dict["equation"])
    (rtype == "three-body" || rtype == "falloff") &&
        error("load_mechanism: kinetic-order is not supported on $rtype rows — the " *
              "third-body [M]_eff factor is not a per-species power. Row: \"$eq\".")
    ko isa AbstractDict ||
        error("load_mechanism: kinetic-order must be a species→order mapping (e.g. " *
              "{ICNOO: 1.0}); the effective total order is the per-species sum and is " *
              "never stated directly. Got: $ko. Row: \"$eq\".")
    out = Dict{SpeciesID,Float64}()
    for (name, ν) in ko
        sname = String(name)
        haskey(name_to_id, sname) ||
            error("load_mechanism: kinetic-order references unknown species \"$sname\". Row: \"$eq\".")
        sid = name_to_id[sname]
        haskey(reactants, sid) ||
            error("load_mechanism: kinetic-order species \"$sname\" is not a reactant of \"$eq\".")
        ν isa Real && isfinite(ν) && ν >= 0 ||
            error("load_mechanism: kinetic-order for \"$sname\" must be a finite number " *
                  "≥ 0 (a negative power would divide by a concentration; 0 is legal " *
                  "zero-order kinetics). Got: $ν. Row: \"$eq\".")
        out[sid] = Float64(ν)
    end
    return out
end

"Parse one reaction dict into ReactionData, dispatching the YAML `type` string through
 `parsers`. Returns `nothing` for a type with no parser — the caller counts and
 aggregates the skip into one warning."
function _build_reaction(rxn_dict, parsers::Dict{String,Function},
                         name_to_id::Dict{String,SpeciesID}, ctx::_UnitCtx,
                         parsed=_parse_equation(rxn_dict["equation"],keys(name_to_id)))
    eq = String(rxn_dict["equation"])
    reactants = _names_to_ids(parsed.reactants, name_to_id)
    products  = _names_to_ids(parsed.products,  name_to_id)
    rtype = get(rxn_dict, "type", "elementary")
    parser = get(parsers, rtype, nothing)
    parser === nothing && return nothing
    orders = _parse_kinetic_order(rxn_dict, rtype, reactants, name_to_id)
    # Reversible rows reject overrides: the thermodynamic reverse (kf/K_c) requires
    # mass-action stoichiometry — with N_eff ≠ Σν one kf would need two different units
    # (conc^(1-N_eff)·s⁻¹ forward vs conc^(1-Σν)·s⁻¹ reverse), which the symbolic unit
    # check rejects. P3 grilling amendment, 2026-11-09.
    if !isempty(orders) && parsed.reversible
        error("load_mechanism: `kinetic-order` on a reversible (`<=>`) row is not supported — " *
              "the thermodynamic reverse rate (kf/K_c) requires mass-action stoichiometry " *
              "(one kf cannot carry both branch units). Use an irreversible row (`=>`) or " *
              "remove the override. Equation: $eq")
    end
    # Per-row ctx: the effective order (Σ overrides, ν default) rides the ctx so built-in
    # parsers and custom handlers consume ONE order source (see `convert_afactor(A, ctx)`).
    # When no override exists this is bitwise the former sum(values(reactants)).
    # init=0.0: an empty reactants side (source term `=> A`) is order 0 — the bare sum
    # would throw on the empty collection (source rows never reached this sum before).
    eff_order = sum(get(orders, sid, ν) for (sid, ν) in reactants; init=0.0)
    rowctx = _UnitCtx(ctx.length_m, ctx.ea_J_per_mol, ctx.amount_per_mol, eff_order)
    kin = parser(rxn_dict, reactants, name_to_id, rowctx)

    # reversibility: <=> → ThermoReverse (default); => → Irreversible
    reverse_policy = parsed.reversible ? ThermoReverse() : Irreversible()
    duplicate = Bool(get(rxn_dict, "duplicate", false))
    meta = ReactionMeta(duplicate=duplicate, orders=orders)
    return ReactionData(reactants=reactants, products=products,
                        kinetics=kin, reverse_policy=reverse_policy, meta=meta)
end

include("phase_graph.jl")
include("interface_reactions.jl")

function _gas_row(src,row,eq,u,parsers,names)
    kind = get(row,"type",eq.third_body ? "three-body" : "elementary")
    row = Dict{String,Any}(row)
    row["type"] = kind
    builtin = haskey(DEFAULT_RATE_PARSERS,kind) && parsers[kind] === DEFAULT_RATE_PARSERS[kind]
    if builtin && haskey(row,"orders")
        haskey(row,"kinetic-order") && throw(ArgumentError("orders conflicts with kinetic-order"))
        row["kinetic-order"] = row["orders"]
    end
    ctx = _UnitCtx(_CT_LENGTH[u["length"]], _ea(1.,u,src.R), inv(_CT_AMOUNT[u["quantity"]]))
    if builtin
        if src.strict
            fields = if kind == "falloff"
                ("low-P-rate-constant","high-P-rate-constant","Troe","efficiencies","default-efficiency")
            elseif kind == "three-body"
                ("rate-constant","efficiencies","default-efficiency")
            elseif kind == "pressure-dependent-Arrhenius"
                ("rate-constants",)
            else
                ("rate-constant","orders","kinetic-order")
            end
            for key in keys(row)
                key in fields || key in ("type","id","equation","units","duplicate","negative-A","note","description") ||
                    throw(ArgumentError("unsupported $kind field $key"))
            end
            eq.third_body && !(kind in ("three-body","falloff")) &&
                throw(ArgumentError("$kind is incompatible with third body M"))
        end
        if src.strict || u["time"] != "s" || any(k -> haskey(row,k) && !(row[k] isa AbstractDict &&
                !haskey(row[k],"units") && get(row[k],"A",nothing) isa Real &&
                get(row[k],"Ea",nothing) isa Real), ("rate-constant","low-P-rate-constant","high-P-rate-constant"))
            powers = get(row,"kinetic-order",Dict())
            n = sum(get(powers,k,v) for (k,v) in eq.reactants; init=0.)
            function convert_rate(rc,n)
                A,b,Ea = _arrhenius_values(rc,u,src.R,3*(n-1),1-n)
                src.strict && A < 0 && !get(row,"negative-A",false) &&
                    throw(ArgumentError("negative A requires negative-A"))
                Dict("A"=>A,"b"=>b,"Ea"=>Ea)
            end
            if kind == "falloff"
                row["high-P-rate-constant"] = convert_rate(row["high-P-rate-constant"], n)
                row["low-P-rate-constant"] = convert_rate(row["low-P-rate-constant"], n+1)
            elseif kind == "pressure-dependent-Arrhenius"
                row["rate-constants"] = [merge(convert_rate(rc,n),Dict("P"=>_quantity(rc["P"],u["pressure"],:pressure,src.R))) for rc in row["rate-constants"]]
            else
                row["rate-constant"] = convert_rate(row["rate-constant"], n+(kind=="three-body"))
            end
            ctx = _UnitCtx(1.,1.)
        end
    end
    return _build_reaction(row,parsers,names,ctx,eq)
end

function _gas_definition(src,p,parsers)
    data = _species_list(src,p)
    sp = data.species
    names = Dict(s.name=>s.id for s in sp)
    pressure = first(data.pressures)
    for (s,pref) in zip(sp,data.pressures)
        isapprox(pref,pressure;rtol=1e-12) || throw(ArgumentError(
            "inconsistent reference-pressure for $(first(sp).name) ($pressure Pa) and $(s.name) ($pref Pa)"))
    end
    reactions = ReactionData[]
    sources = RowSource[]
    skipped = Dict{String,Int}()
    seen = Dict{Tuple,Int}()
    excluded = _reaction_rows(src,p,keys(names)) do row,eq,u,source
        rx = _gas_row(src,row,eq,u,parsers,names)
        if isnothing(rx)
            kind = row["type"]
            src.strict && throw(ArgumentError("unsupported gas rate type $kind"))
            skipped[kind] = get(skipped,kind,0) + 1
            return
        end
        if src.strict
            _check_balance(rx.reactants,rx.products,k->sp[k],k->0,eq.reversible)
            signature = (rx.reactants,rx.products,get(row,"type","elementary"))
            previous = get!(seen,signature,length(reactions)+1)
            if previous <= length(reactions) && !(reactions[previous].meta.duplicate && rx.meta.duplicate)
                throw(ArgumentError("unmarked duplicate of $(sources[previous].id)"))
            end
        end
        push!(reactions,rx)
        push!(sources,source)
    end
    if !isempty(skipped)
        detail = join(["$k ×$v" for (k,v) in sort(collect(skipped))], ", ")
        @warn "load_mechanism: skipped $(sum(values(skipped))) reactions with unsupported rate types $detail. Pass rate_type_handlers to handle them."
    end
    return (; data,reactions,sources,excluded,pressure,state=_phase_state(src,p))
end

_same_definition(x,y) = typeof(x) === typeof(y) &&
    all(f -> _same_definition(getfield(x,f),getfield(y,f)), fieldnames(typeof(x)))
_same_definition(x::Number,y::Number) = isapprox(x,y;rtol=1e-12)
_same_definition(x::AbstractString,y::AbstractString) = x == y
_same_definition(x::Symbol,y::Symbol) = x === y
_same_definition(x::AbstractArray,y::AbstractArray) =
    size(x) == size(y) && all(_same_definition(a,b) for (a,b) in zip(x,y))
_same_definition(x::AbstractDict,y::AbstractDict) =
    keys(x) == keys(y) && all(_same_definition(x[k],y[k]) for k in keys(x))

function _record_species!(catalog,id,data)
    for (i,s) in enumerate(data.sources)
        catalog.species_sources[id,i] = s
        catalog.reference_pressures[id,i] = data.pressures[i]
    end
end

"""
    load_mechanism(path, paths...; phase=nothing, convention=nothing, vacancies=Dict(),
                   data_dirs=[], rate_type_handlers=Dict())

Read a Cantera mechanism. By default include the unique ideal gas and its surfaces.
Select a gas alone or a surface with its adjacent gas by name. External references
resolve relative to their source, then in `data_dirs` and `CANTERA_DATA`.
Multiphase inputs use `:cantera` constants even when selecting the gas alone.
Pure gas inputs retain the `:legacy` defaults and rate handler extension.
"""
function load_mechanism(path::AbstractString, paths::AbstractString...; phase=nothing,
                        convention=nothing, vacancies=Dict(), data_dirs=String[],
                        rate_type_handlers=Dict{String,Function}())::Mechanism
    data_dirs isa AbstractString && (data_dirs = [data_dirs])
    dirs = String[data_dirs...; split(get(ENV,"CANTERA_DATA",""), Sys.iswindows() ? ';' : ':';keepempty=false)...]
    src = _Sources(dirs, Dict(), _Phase[], Dict(), R_GAS, false)
    files = unique([_document(src,file,pwd()) for file in (path,paths...)])
    for doc in files
        group = _phase_entries(doc, "phases")
        allunique(_phase_id,group) || throw(ArgumentError("$(doc.file) duplicate phase name"))
        append!(src.roots, group)
    end
    multi = length(files)>1 || any(p -> _model(p) == "ideal-surface" || haskey(p.row,"adjacent-phases"),src.roots)
    conv = something(convention, multi ? :cantera : :legacy)
    conv in (:legacy,:cantera) || throw(ArgumentError("choose :legacy or :cantera"))
    src.strict = multi || conv === :cantera
    src.R = conv === :cantera ? R_SI : R_GAS
    src.defaults = Dict("quantity"=>src.strict ? "kmol" : "mol","length"=>"m",
                        "time"=>"s","pressure"=>"Pa","energy"=>"J")
    gases, surfaces, links = _select_phases(src, isnothing(phase) ? nothing : String(phase))
    primary = first(gases)
    gid = _phase_id(primary)
    if length(files)>1
        roots = [p for p in src.roots if p.doc === first(files) && _model(p)=="ideal-gas"]
        primary = _one_phase(roots,gid,first(files).file)
        append!(gases,[p for p in src.roots if _phase_id(p)==gid && _model(p)=="ideal-gas"])
    end
    parsers = merge(DEFAULT_RATE_PARSERS,rate_type_handlers)
    readgas(p) = _context(() -> _gas_definition(src,p,parsers),"$(p.doc.file)/phases/$gid")
    gas = readgas(primary)
    for other in unique(gases)
        other == primary && continue
        test = readgas(other)
        _same_definition(gas.data.species,test.data.species) &&
            _same_definition(gas.reactions,test.reactions) && _same_definition(gas.pressure,test.pressure) ||
            throw(ArgumentError("conflicting gas $gid species, thermo or reactions in $(primary.doc.file) and $(other.doc.file)"))
    end
    models = Dict(_phase_id(p)=>_model(p) for p in [primary;surfaces])
    catalog = PhaseCatalog(; gas_id=gid,phase_models=models,gas_state=gas.state,gas_source=primary.doc.file,
                            gas_rows=gas.sources,connections=links)
    _record_species!(catalog,gid,gas.data)
    catalog.excluded[gid] = gas.excluded
    hints = Dict(String(k)=>String(v) for (k,v) in vacancies)
    for p in surfaces
        id = _phase_id(p)
        _context("$(p.doc.file)/phases/$id") do
            data = _species_list(src,p)
            _record_species!(catalog,id,data)
            catalog.surfaces[id], catalog.excluded[id] =
                _surface_definition(src,p,gas.data.species,gid,data,pop!(hints,id,nothing))
        end
    end
    isempty(hints) || throw(ArgumentError("vacancies for unselected phases $(keys(hints))"))
    thermo = ThermoDatabase(Dict(s.name=>s.thermo for s in gas.data.species if !isnothing(s.thermo)))
    return Mechanism(gas.data.species,gas.reactions,thermo,gas.data.elements,src.R,gas.pressure,catalog)
end
