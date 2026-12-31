# Standard atomic masses (kg/mol, §5.6 strict-SI quantity=mol).
# Covers elements common in gas-phase combustion mechanisms; extend as needed.
"""
    ATOMIC_MASSES

`Dict{String,Float64}` of standard atomic masses in kg/mol, covering elements common
in gas-phase combustion mechanisms. Consumed by `molecular_weight`; extend as needed
for other chemistries.
"""
const ATOMIC_MASSES = Dict{String,Float64}(
    "H"  => 0.001008,
    "O"  => 0.015999,
    "C"  => 0.012011,
    "N"  => 0.014007,
    "Ar" => 0.039948,
    "He" => 0.004003,
    "S"  => 0.03206,
    "Cl" => 0.03545,
    "Na" => 0.022990,
    "Mg" => 0.024305,
    "Si" => 0.028085,
    "K"  => 0.039098,
    "Ca" => 0.040078,
)

# Cantera 3.2 Element weights are g/mol. Keep rounded legacy masses for gas-only imports.
const _CT_MASSES = Dict(element => weight/1000 for (element,weight) in (
    "H"=>1.008, "He"=>4.002602, "Li"=>6.94, "Be"=>9.0121831, "B"=>10.81,
    "C"=>12.011, "N"=>14.007, "O"=>15.999, "F"=>18.998403163, "Ne"=>20.1797,
    "Na"=>22.98976928, "Mg"=>24.305, "Al"=>26.9815384, "Si"=>28.085, "P"=>30.973761998,
    "S"=>32.06, "Cl"=>35.45, "Ar"=>39.95, "K"=>39.0983, "Ca"=>40.078,
    "Sc"=>44.955908, "Ti"=>47.867, "V"=>50.9415, "Cr"=>51.9961, "Mn"=>54.938043,
    "Fe"=>55.845, "Co"=>58.933194, "Ni"=>58.6934, "Cu"=>63.546, "Zn"=>65.38,
    "Ga"=>69.723, "Ge"=>72.63, "As"=>74.921595, "Se"=>78.971, "Br"=>79.904,
    "Kr"=>83.798, "Rb"=>85.4678, "Sr"=>87.62, "Y"=>88.90584, "Zr"=>91.224,
    "Nb"=>92.90637, "Mo"=>95.95, "Ru"=>101.07, "Rh"=>102.90549, "Pd"=>106.42,
    "Ag"=>107.8682, "Cd"=>112.414, "In"=>114.818, "Sn"=>118.71, "Sb"=>121.76,
    "Te"=>127.6, "I"=>126.90447, "Xe"=>131.293, "Cs"=>132.90545196, "Ba"=>137.327,
    "La"=>138.90547, "Ce"=>140.116, "Pr"=>140.90766, "Nd"=>144.242, "Sm"=>150.36,
    "Eu"=>151.964, "Gd"=>157.25, "Tb"=>158.925354, "Dy"=>162.5, "Ho"=>164.930328,
    "Er"=>167.259, "Tm"=>168.934218, "Yb"=>173.045, "Lu"=>174.9668, "Hf"=>178.49,
    "Ta"=>180.94788, "W"=>183.84, "Re"=>186.207, "Os"=>190.23, "Ir"=>192.217,
    "Pt"=>195.084, "Au"=>196.96657, "Hg"=>200.592, "Tl"=>204.38, "Pb"=>207.2,
    "Bi"=>208.9804, "Th"=>232.0377, "Pa"=>231.03588, "U"=>238.02891, "E"=>0.000548579909065
))

"Molar mass [kg/mol] from elemental composition (canonical SI, quantity=mol).
 Throws on unknown element so missing data is caught at parse time."
function molecular_weight(composition::Dict{String,Int}, masses=ATOMIC_MASSES)::Float64
    mw = 0.0
    for (elem, count) in composition
        haskey(masses, elem) || haskey(_CT_MASSES, elem) ||
            error("molecular_weight: unknown element \"$elem\"; extend ATOMIC_MASSES")
        mw += get(masses,elem,get(_CT_MASSES,elem,0.)) * count
    end
    return mw
end
