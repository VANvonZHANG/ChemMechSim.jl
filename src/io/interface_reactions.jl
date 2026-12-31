function _reaction_rows(f, src, p, allowed)
    surface = _model(p) == "ideal-surface"
    kinetics = get(p.row, "kinetics", nothing)
    valid = surface ? ("surface","interface","none") : ("gas","bulk","none")
    src.strict && !isnothing(kinetics) && !(kinetics in valid) &&
        throw(ArgumentError("unsupported kinetics $kinetics"))
    default = haskey(p.doc.data, "reactions") &&
        (all(q -> !haskey(q.row,"adjacent-phases"),src.roots) || kinetics !== nothing || surface) ? "all" : "none"
    choice = get(p.row,"reactions",default)
    excluded = Pair{RowSource,String}[]
    (kinetics == "none" || choice == "none") && return excluded
    seen = Set{Tuple{String,String,Int}}()
    for spec in (choice isa AbstractVector ? choice : [choice])
        key, rule = if spec isa AbstractDict
            only(spec)
        elseif spec in ("all","declared-species")
            ("reactions",spec)
        else
            (spec,"all")
        end
        rule == "none" && continue
        rule in ("all","declared-species") || throw(ArgumentError("unknown reaction selector $rule"))
        doc, section = _section(src, p.doc, key)
        for (i,row,u) in _entries(src,doc,section)
            origin = (doc.file, section, i)
            origin in seen && continue
            push!(seen, origin)
            id = string(get(row, "id", "$section/$i"))
            source = RowSource(origin..., id, get(row,"equation",""))
            _context("$(doc.file)/$section[$i] $id $(source.equation)") do
                eq = _parse_equation(row["equation"],allowed;surface)
                unknown = setdiff(union(keys(eq.reactants),keys(eq.products)), allowed)
                if !isempty(unknown)
                    rule == "declared-species" || throw(ArgumentError("equation unknown species $unknown"))
                    push!(excluded, source => "declared-species: $(join(sort!(collect(unknown)), ", "))")
                    return
                end
                if haskey(row,"efficiencies") && get(p.row,"skip-undeclared-third-bodies",false)
                    row = copy(row)
                    row["efficiencies"] = filter(kv -> first(kv) in allowed,row["efficiencies"])
                end
                f(row, eq, _units(u, row, src.R), source)
            end
        end
    end
    return excluded
end

function _check_balance(lhs,rhs,sp,sites,reversible)
    residual = Dict{String,Float64}()
    site_residual = 0.
    for (sign, side) in ((-1,lhs),(1,rhs)), (key,nu) in side
        nu > 0 && isfinite(nu) || throw(ArgumentError("invalid stoichiometry $nu"))
        item = sp(key)
        reversible && isnothing(item.thermo) &&
            throw(ArgumentError("reverse rate requires thermo for $(item.name)"))
        for (el,count) in item.elements
            residual[el] = get(residual,el,0.) + sign*count*nu
        end
        site_residual += sign*nu*sites(key)
    end
    abs(site_residual) <= 1e-12 || throw(ArgumentError("unbalanced sites ($site_residual)"))
    all(abs(x) <= 1e-12 for x in values(residual)) ||
        throw(ArgumentError("unbalanced composition or charge $residual"))
end

function _coverage_parameters(v,u,R)
    if v isa AbstractDict
        all(k -> k in ("a","m","E","units"),keys(v)) || throw(ArgumentError("invalid coverage-dependencies $v"))
        u = _units(u,v,R)
        a,m,E = v["a"],v["m"],v["E"]
    else
        length(v) == 3 || throw(ArgumentError("coverage-dependencies needs [a,m,E]"))
        a,m,E = v
    end
    isfinite(a) && isfinite(m) || throw(ArgumentError("nonfinite coverage-dependencies"))
    poly = E isa AbstractVector ? E : (E,)
    length(poly) in 1:4 || throw(ArgumentError("coverage-dependencies E requires one to four terms"))
    return a,m,ntuple(i -> i <= length(poly) ? _ea(poly[i],u,R) : 0.,4)
end

function _surface_definition(src,p,gas,gid,parsed,vacancy)
    id = _phase_id(p)
    items, sites = parsed.species, parsed.sites
    u = _phase_units(src,p)
    density = _rate_value(p.row["site-density"], u, -2, 1, 0)
    isfinite(density) && density > 0 || throw(ArgumentError("site-density must be finite and positive"))
    free = nothing
    if !isnothing(vacancy)
        free = findfirst(s -> s.name == String(vacancy), items)
        !isnothing(free) && sites[free] == 1 || throw(ArgumentError("invalid vacancy $vacancy (requires one site)"))
    end
    owners = Dict{String,Vector{PhaseSpecies}}()
    for (domain, group) in ((gid,gas),(id,items)), s in group
        push!(get!(owners,s.name,PhaseSpecies[]), (domain,s.id))
    end
    function lookup(name)
        matches = get(owners,name,PhaseSpecies[])
        length(matches) == 1 || throw(ArgumentError("unknown or ambiguous species $name"))
        only(matches)
    end
    item(k) = k[1] == gid ? gas[k[2]] : items[k[2]]
    size_of(k) = k[1] == gid ? 0 : sites[k[2]]
    rows = SurfaceReaction[]
    excluded = _reaction_rows(src,p,keys(owners)) do row,eq,units,source
        for key in keys(row)
            key in ("equation","type","id","duplicate","orders","negative-orders","nonreactant-orders",
                    "rate-constant","sticking-coefficient","Motz-Wise","sticking-species",
                    "coverage-dependencies","units","note","description","negative-A") ||
                throw(ArgumentError("unsupported surface field '$key'"))
        end
        eq.third_body && throw(ArgumentError("surface reaction does not support third bodies"))
        sticking = haskey(row,"sticking-coefficient")
        sticking != haskey(row,"rate-constant") || throw(ArgumentError("specify exactly one rate-constant or sticking-coefficient"))
        kind = sticking ? "sticking-Arrhenius" : "interface-Arrhenius"
        get(row,"type",kind) == kind || throw(ArgumentError("unsupported or conflicting type $(row["type"])"))
        !sticking && (haskey(row,"sticking-species") || haskey(row,"Motz-Wise")) &&
            throw(ArgumentError("sticking-species and Motz-Wise require sticking-coefficient"))
        lhs = Dict(lookup(name)=>nu for (name,nu) in eq.reactants)
        rhs = Dict(lookup(name)=>nu for (name,nu) in eq.products)
        _check_balance(lhs,rhs,item,size_of,eq.reversible)
        electrons(side) = sum(n*get(item(k).elements,"E",0) for (k,n) in side if k[1] == id; init=0.)
        isapprox(electrons(lhs),electrons(rhs);atol=1e-12) ||
            throw(ArgumentError("electrochemical charge transfer is unsupported"))
        powers = copy(lhs)
        for (name,n) in get(row,"orders",Dict())
            eq.reversible && throw(ArgumentError("orders on reversible reaction"))
            k = lookup(name)
            haskey(lhs,k) || get(row,"nonreactant-orders",false) || throw(ArgumentError("nonreactant orders $name"))
            isfinite(n) && (n >= 0 || get(row,"negative-orders",false)) || throw(ArgumentError("invalid orders $name"))
            powers[k] = n
        end
        cov = Dict{PhaseSpecies,CoverageParameters}()
        for (name,v) in get(row,"coverage-dependencies",Dict())
            k = lookup(name)
            k[1] == id || throw(ArgumentError("coverage-dependencies $name is not on $id"))
            cov[k] = _coverage_parameters(v,units,src.R)
        end
        ng = sum(n for (k,n) in powers if k[1] == gid; init=0.)
        ns = sum(n for (k,n) in powers if k[1] == id; init=0.)
        rate = row[sticking ? "sticking-coefficient" : "rate-constant"]
        A,b,Ea = _arrhenius_values(rate, units, src.R, 3ng+2ns-2, 1-ng-ns; sticking)
        incident = nothing
        if sticking
            candidates = filter(k -> k[1] == gid, collect(keys(lhs)))
            incident = if haskey(row,"sticking-species")
                lookup(row["sticking-species"])
            elseif length(candidates) == 1
                only(candidates)
            else
                throw(ArgumentError("specify sticking-species for ambiguous incident gas"))
            end
            incident in candidates && item(incident).molecular_weight > 0 ||
                throw(ArgumentError("sticking-species must be a gas reactant with mass"))
            A >= 0 && !(b == Ea == 0 && isempty(cov) && A > 1) ||
                throw(ArgumentError("invalid sticking-coefficient $A"))
        elseif A < 0 && !get(row,"negative-A",false)
            throw(ArgumentError("negative A requires negative-A"))
        end
        mw = sticking && get(row,"Motz-Wise",get(p.row,"Motz-Wise",false))
        duplicate = get(row,"duplicate",false)
        for old in rows
            old.reactants == lhs && old.products == rhs || continue
            old.duplicate && duplicate || throw(ArgumentError("unmarked duplicate of $(old.source.id)"))
        end
        push!(rows,SurfaceReaction(source,lhs,rhs,powers,eq.reversible,duplicate,A,b,Ea,incident,mw,cov))
    end
    return SurfaceDefinition(id,items,sites,density,free,rows,_phase_state(src,p),p.doc.file), excluded
end
