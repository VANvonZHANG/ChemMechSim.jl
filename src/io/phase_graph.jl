struct _Document
    file::String
    data::Dict
end

struct _Phase
    doc::_Document
    row::Dict
    section::String
end

function _phase_entries(doc, section)
    entries = _Phase[]
    for (i,row) in enumerate(doc.data[section])
        i == 1 && haskey(row,"units") && length(row) == 1 && continue
        haskey(row,"name") && haskey(row,"thermo") ||
            throw(ArgumentError("$(doc.file)/$section[$i] missing phase name or thermo"))
        push!(entries,_Phase(doc,row,section))
    end
    return entries
end

_phase_id(p::_Phase) = String(p.row["name"])
_model(p::_Phase) = p.row["thermo"]

mutable struct _Sources
    dirs::Vector{String}
    documents::Dict{String,_Document}
    roots::Vector{_Phase}
    defaults::Dict{String,String}
    R::Float64
    strict::Bool
end

function _context(f, label)
    try
        f()
    catch e
        e isa InterruptException && rethrow()
        msg = "$label: $(sprint(showerror, e))"
        e isa ArgumentError && throw(ArgumentError(msg))
        error(msg)
    end
end

function _document(src, name, dir)
    for base in (dir, src.dirs...)
        file = joinpath(base, name)
        isfile(file) || continue
        file = realpath(file)
        return get!(src.documents, file) do
            _Document(file, YAML.load_file(file))
        end
    end
    throw(ArgumentError("missing YAML reference $name from $dir"))
end

function _section(src, doc, key)
    parts = rsplit(key, '/'; limit=2)
    other = length(parts) == 1 ? doc : _document(src, first(parts), dirname(doc.file))
    section = last(parts)
    haskey(other.data, section) || throw(ArgumentError("$(other.file): missing section $section"))
    return other, String(section)
end

function _entries(src, doc, section)
    u = _units(src.defaults, doc.data, src.R)
    rows = doc.data[section]
    rows isa AbstractVector || throw(ArgumentError("$(doc.file)/$section must be a sequence"))
    firstrow = 1
    if !isempty(rows) && haskey(rows[1],"units") && length(rows[1]) == 1
        u = _units(u, first(rows), src.R)
        firstrow += 1
    end
    return ((i-firstrow+1, rows[i], u) for i in firstrow:length(rows))
end

function _one_phase(candidates, id, origin)
    matches = [p for p in candidates if _phase_id(p) == id]
    isempty(matches) && throw(ArgumentError("$origin: unknown phase $id"))
    length(matches) == 1 || throw(ArgumentError("$origin: ambiguous phase $id"))
    only(matches)
end

function _adjacent(src, p)
    out = _Phase[]
    for ref in get(p.row,"adjacent-phases",[])
        if ref isa AbstractDict
            key, names = only(ref)
            doc, section = _section(src, p.doc, key)
            candidates = _phase_entries(doc, section)
            names == "all" && (names = _phase_id.(candidates))
            for name in names
                push!(out, _one_phase(candidates, name, key))
            end
        else
            local_phases = filter(q -> _phase_id(q) == ref, _phase_entries(p.doc,p.section))
            candidates = isempty(local_phases) ? [q for q in src.roots if q.doc === first(src.roots).doc] : local_phases
            push!(out, _one_phase(candidates, ref, "adjacent-phases"))
        end
    end
    return out
end

function _select_phases(src, phase)
    roots = src.roots
    chosen = if isnothing(phase)
        [p for p in roots if _model(p) in ("ideal-gas","ideal-surface") || haskey(p.row,"adjacent-phases")]
    else
        matches = [p for p in roots if _phase_id(p) == phase]
        if isempty(matches)
            for p in roots, ref in get(p.row,"adjacent-phases",[])
                ref isa AbstractDict || continue
                key, names = only(ref)
                names == "all" || phase in names || continue
                doc, section = _section(src,p.doc,key)
                append!(matches,filter(q -> _phase_id(q) == phase,_phase_entries(doc,section)))
            end
        end
        isempty(matches) && throw(ArgumentError("unknown phase $phase"))
        matches
    end
    seen = Set{Tuple{String,String}}()
    selected = _Phase[]
    links = PhaseConnection[]
    function visit(p, chain)
        id = _phase_id(p)
        key = (p.doc.file,id)
        label = "$(p.doc.file)/phases/$id"
        label in chain && throw(ArgumentError("adjacent-phases cycle $(join([chain;label], " -> "))"))
        key in seen && return
        _context(join([chain;label], " -> ")) do
            adj = _adjacent(src, p)
            if _model(p) != "ideal-gas" || !isempty(adj)
                push!(links, PhaseConnection(id, _phase_id.(adj), p.doc.file))
            end
            push!(selected, p)
            for other in adj
                visit(other, [chain;label])
            end
            push!(seen, key)
        end
    end
    for p in chosen
        visit(p, String[])
    end
    models = Dict(_phase_id(p)=>_model(p) for p in selected)
    _check_references(keys(models), links)
    _check_physics(models, links)
    gases = filter(p -> _model(p) == "ideal-gas", selected)
    surfaces = filter(p -> _model(p) == "ideal-surface", selected)
    length(unique(_phase_id.(gases))) == 1 ||
        throw(ArgumentError("expected one ideal-gas, found $(_phase_id.(gases)). Select phase explicitly"))
    allunique(_phase_id, surfaces) && all(p -> _phase_id(p) != _phase_id(first(gases)), surfaces) ||
        throw(ArgumentError("duplicate phase name"))
    return gases, surfaces, links
end

function _phase_units(src, p)
    units = _units(src.defaults, p.doc.data, src.R)
    firstrow = first(p.doc.data[p.section])
    if haskey(firstrow,"units") && length(firstrow) == 1
        units = _units(units,firstrow,src.R)
    end
    return _units(units,p.row,src.R)
end

function _phase_state(src, p)
    state = Dict{String,Any}(get(p.row, "state", Dict()))
    units = _units(_phase_units(src,p), state, src.R)
    haskey(state,"T") && (state["T"] = _quantity(state["T"], "K", :temperature, src.R))
    haskey(state,"P") && (state["P"] = _quantity(state["P"], units["pressure"], :pressure, src.R))
    for key in ("T","P")
        haskey(state,key) && state[key] <= 0 && throw(ArgumentError("state.$key must be positive"))
    end
    haskey(state,"X") && haskey(state,"Y") && throw(ArgumentError("state specifies both X and Y"))
    state
end

function _species_list(src, p)
    items = p.row["species"]
    items isa AbstractString && (items = [Dict("species"=>items)])
    requests = Tuple{_Document,String,Any}[]
    for item in items
        if item isa AbstractDict
            key, names = only(item)
            doc, section = _section(src, p.doc, key)
            push!(requests, (doc, section, names))
        elseif !isempty(requests) && last(requests)[1] === p.doc &&
                last(requests)[2] == "species" && last(requests)[3] isa Vector{String}
            push!(last(requests)[3], item)
        else
            push!(requests, (p.doc, "species", String[item]))
        end
    end
    out = SpeciesData[]
    sites = Int[]
    sources = RowSource[]
    pressures = Float64[]
    elements = String.(get(p.row,"elements",String[]))
    names_seen = Set{String}()
    for (doc, section, names) in requests
        names == "none" && continue
        rows = collect(_entries(src, doc, section))
        requested = names == "all" ? [r["name"] for (_,r,_) in rows] : names
        index = Dict{String,Int}()
        for (i,r,_) in rows
            name = r["name"]
            haskey(index,name) && name in requested &&
                throw(ArgumentError("$(doc.file)/$section duplicate species $name"))
            index[name] = i
        end
        for name in requested
            _context("$(doc.file)/$section species $name") do
                haskey(index,name) || throw(ArgumentError("unresolved species $name"))
                i, row, units = rows[index[name]]
                u = _units(units, row, src.R)
                src.strict && !haskey(row,"composition") && throw(ArgumentError("missing composition"))
                comp = Dict{String,Int}(get(row,"composition",Dict()))
                if !isempty(elements) && !issubset(keys(comp), elements)
                    get(p.row,"skip-undeclared-elements",false) && return
                    src.strict && throw(ArgumentError("undeclared elements in $comp"))
                end
                name in names_seen && throw(ArgumentError("duplicate species $name"))
                push!(names_seen,name)
                mw = molecular_weight(comp,src.strict ? _CT_MASSES : ATOMIC_MASSES)
                th = get(row, "thermo", nothing)
                pref = src.R == R_SI ? ONE_ATM : P_STD
                model = nothing
                if th !== nothing
                    tu = _units(u, th, src.R)
                    if haskey(th,"reference-pressure")
                        pref = _quantity(th["reference-pressure"], tu["pressure"], :pressure, src.R)
                        pref > 0 || throw(ArgumentError("reference-pressure must be positive"))
                    end
                    model = _read_thermo(th, tu, src.R)
                    if !src.strict && isempty(comp) && model isa ConstantCp &&
                            all(k -> get(th,k,0) == 0, ("h0","s0","cp0"))
                        model = nothing
                    end
                end
                push!(out, SpeciesData(id=length(out)+1, name=name, elements=comp,
                                       molecular_weight=mw, thermo=model))
                n = get(row,"sites",1)
                isinteger(n) && n > 0 || throw(ArgumentError("sites must be a positive integer"))
                push!(sites, Int(n))
                push!(pressures, pref)
                push!(sources, RowSource(doc.file,section,i,name,""))
            end
        end
    end
    isempty(out) && throw(ArgumentError("no species selected"))
    return (; species=out, sites, elements, sources, pressures)
end
