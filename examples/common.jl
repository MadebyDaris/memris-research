# Shared plotting style, memristor subcircuits, and output helpers for examples/.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")   # headless rendering (no display)

using Jyce
using Plots
using Printf
using Statistics
using LinearAlgebra
using Random

const EXAMPLES_DIR = @__DIR__
const FIGURES_DIR = joinpath(EXAMPLES_DIR, "figures")
mkpath(FIGURES_DIR)

# Clean, colorblind-friendly palette
const PALETTE = [
    "#1f4e79", # deep navy
    "#d95f02", # warm orange
    "#2e8b57", # sea green
    "#b22222", # crimson
    "#6a3d9a", # royal purple
    "#17a2b8", # teal
    "#8c564b", # brown
    "#555555", # slate gray
]

function setup_plots!()
    gr()
    default(
        fontfamily = "sans-serif",
        linewidth = 1.8,
        framestyle = :box,
        grid = true,
        gridalpha = 0.18,
        minorgrid = false,
        legendfontsize = 8,
        guidefontsize = 9,
        tickfontsize = 8,
        titlefontsize = 10,
        dpi = 200,
        background_color = :white,
        margin = 4Plots.mm,
    )
    return nothing
end

function figpath(name::AbstractString)
    mkpath(FIGURES_DIR)
    return joinpath(FIGURES_DIR, name)
end

function save_fig(p, name::AbstractString)
    path = figpath(name)
    savefig(p, path)
    @printf("  -> saved %s\n", relpath(path, dirname(EXAMPLES_DIR)))
    return path
end

# ---------------------------------------------------------------------------
# Reusable SPICE memristor subcircuit models (compatible with Xyce via Jyce)
# ---------------------------------------------------------------------------

"""
Biolek/HP linear ion-drift memristor with selectable window function:
- `wtype = 0`: linear (no window, clamped softly via smooth tanh/clamp or small drift)
- `wtype = 1`: Joglekar window: f(x,p) = 1 - (2x - 1)^(2p)
- `wtype = 2`: Biolek window:   f(x,p) = 1 - (x - stp(-i))^(2p)
Exposes external state pin `xsv` (potential = normalized state x = w/D ∈ [0, 1]).
"""
const MEMRISTOR_SUBCKT_BIOLEK_3T = raw"""
.SUBCKT mem_joglekar plus minus xsv PARAMS:
+ Ron=100 Roff=16K Rinit=11K D=10N uv=10F p=1
Gx 0 xsv value={I(Emem)*uv*Ron/D**2*if(V(xsv)>=0.9999,if(I(Emem)>0,0,1),if(V(xsv)<=0.0001,if(I(Emem)<0,0,1),1))*(1-pow(2*max(min(V(xsv),0.9999),0.0001)-1,2*p))}
Cx xsv 0 1 IC={(Roff-Rinit)/(Roff-Ron)}
Raux xsv 0 1e9
Emem plus aux value={-I(Emem)*max(min(V(xsv),0.9999),0.0001)*(Roff-Ron)}
Roff aux minus {Roff}
.ENDS mem_joglekar

.SUBCKT mem_biolek plus minus xsv PARAMS:
+ Ron=100 Roff=16K Rinit=11K D=10N uv=10F p=1
Gx 0 xsv value={I(Emem)*uv*Ron/D**2*if(V(xsv)>=0.9999,if(I(Emem)>0,0,1),if(V(xsv)<=0.0001,if(I(Emem)<0,0,1),1))*(1-pow(max(min(V(xsv),0.9999),0.0001)-if(-I(Emem)>=0,1,0),2*p))}
Cx xsv 0 1 IC={(Roff-Rinit)/(Roff-Ron)}
Raux xsv 0 1e9
Emem plus aux value={-I(Emem)*max(min(V(xsv),0.9999),0.0001)*(Roff-Ron)}
Roff aux minus {Roff}
.ENDS mem_biolek

.SUBCKT mem_linear plus minus xsv PARAMS:
+ Ron=100 Roff=16K Rinit=11K D=10N uv=10F
Gx 0 xsv value={I(Emem)*uv*Ron/D**2*if(V(xsv)>=0.9999,if(I(Emem)>0,0,1),if(V(xsv)<=0.0001,if(I(Emem)<0,0,1),1))}
Cx xsv 0 1 IC={(Roff-Rinit)/(Roff-Ron)}
Raux xsv 0 1e9
Emem plus aux value={-I(Emem)*max(min(V(xsv),0.9999),0.0001)*(Roff-Ron)}
Roff aux minus {Roff}
.ENDS mem_linear
"""

"""
Two-terminal voltage-threshold memristor (idealized VTEAM-style) as a .SUBCKT:
Only switches when |V(plus, minus)| exceeds vth, so sub-threshold reads are
non-destructive. Smoothly clamps normalized state x ∈ [0.001, 0.999].
"""
const MEMRISTOR_SUBCKT_THRESHOLD = raw"""
.SUBCKT mem_vth plus minus xsv PARAMS:
+ Ron=1K Roff=50K x0=0.2 vth=0.4 k=8.0
Gx 0 xsv value={if(V(plus,minus)>vth, k*(V(plus,minus)-vth)*if(V(xsv)<0.999,1,0), if(V(plus,minus)<-vth, k*(V(plus,minus)+vth)*if(V(xsv)>0.001,1,0), 0))}
Cx xsv 0 1 IC={x0}
Raux xsv 0 1e9
Gmem plus minus value={V(plus,minus)/(Ron*V(xsv) + Roff*(1-V(xsv)))}
.ENDS mem_vth
"""

"""
Compute enclosed area of a pinched hysteresis (figure-8) I-V loop using the
trapezoid rule separately on the positive and negative voltage lobes so the
two oppositely oriented lobes add instead of cancelling.
"""
function loop_area(v::AbstractVector, i::AbstractVector)
    pos = 0.0
    neg = 0.0
    for k in 1:(length(v) - 1)
        dA = (v[k+1] - v[k]) * (i[k+1] + i[k]) / 2
        if (v[k] + v[k+1]) >= 0
            pos += dA
        else
            neg += dA
        end
    end
    return abs(pos) + abs(neg)
end

"""
Return indices of the last full cycle (or all points if fewer than 2 upward zero crossings).
"""
function last_cycle_indices(v::AbstractVector)
    crossings = [k + 1 for k in 1:(length(v) - 1) if v[k] <= 0.0 && v[k+1] > 0.0]
    if length(crossings) >= 2
        return crossings[end-1]:crossings[end]
    end
    return 1:length(v)
end
