# 05 - Passive 0T1R crossbar sneak paths & read bias schemes across array sizes.
#
# Run: julia --project=scripts examples/05_passive_crossbar_sneak_paths.jl
#
# Compares floating, V/2, V/3, and grounded unselected-line schemes when reading
# a worst-case HRS cell surrounded entirely by LRS cells ("all-1s except target").
# Shows how sneak currents ruin read margin as N grows from 2x2 to 32x32.

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("05: Passive crossbar sneak paths & bias schemes (Jyce)...")

const RON = 1e3
const ROFF = 100e3
const VREAD = 0.5
const RSENSE = 50.0

"""
Build an N×N passive crossbar reading cell (ti, tj) with specified bias scheme:
- `:grounded`: unselected wordlines & bitlines grounded (0 V)
- `:floating`: unselected wordlines & bitlines left floating (1 GΩ to gnd)
- `:v2`:       V/2 biasing (unselected rows & cols at Vread/2)
- `:v3`:       V/3 biasing (unselected rows at Vread/3, unselected cols at 2*Vread/3)
Selected row is at Vread; selected column is sensed through Rsense to 0 V.
"""
function build_sneak_crossbar(G::AbstractMatrix, ti::Int, tj::Int, scheme::Symbol)
    N, M = size(G)
    ckt = Circuit(; title = "$(N)x$(M) passive sneak-path test ($scheme)")
    for i in 1:N
        wn = Symbol("w$i")
        if i == ti
            add!(ckt, VoltageSource(Symbol("Vw$i"), wn, :gnd, DC(VREAD)))
        elseif scheme == :grounded
            add!(ckt, VoltageSource(Symbol("Vw$i"), wn, :gnd, DC(0.0)))
        elseif scheme == :v2
            add!(ckt, VoltageSource(Symbol("Vw$i"), wn, :gnd, DC(VREAD / 2)))
        elseif scheme == :v3
            add!(ckt, VoltageSource(Symbol("Vw$i"), wn, :gnd, DC(VREAD / 3)))
        else # :floating
            add!(ckt, Resistor(Symbol("Rfw$i"), wn, :gnd, 1e9))
        end
    end
    for j in 1:M
        bn = Symbol("b$j")
        if j == tj
            add!(ckt, Resistor(Symbol("Rs$j"), bn, :gnd, RSENSE))
        elseif scheme == :grounded
            add!(ckt, VoltageSource(Symbol("Vb$j"), bn, :gnd, DC(0.0)))
        elseif scheme == :v2
            add!(ckt, VoltageSource(Symbol("Vb$j"), bn, :gnd, DC(VREAD / 2)))
        elseif scheme == :v3
            add!(ckt, VoltageSource(Symbol("Vb$j"), bn, :gnd, DC(2 * VREAD / 3)))
        else # :floating
            add!(ckt, Resistor(Symbol("Rfb$j"), bn, :gnd, 1e9))
        end
    end
    for i in 1:N, j in 1:M
        add!(ckt, Resistor(Symbol("R$(i)_$(j)"), Symbol("w$i"), Symbol("b$j"), 1.0 / G[i, j]))
    end
    if scheme == :floating
        output!(ckt, (voltage(Symbol("w$i")) for i in 1:N)..., (voltage(Symbol("b$j")) for j in 1:M)...)
    else
        output!(ckt, voltage(Symbol("b$tj")))
    end
    return ckt
end

sim = Simulator()
sizes = [2, 4, 8, 12, 16, 24, 32]
schemes = [(:grounded, "Grounded (0 V)"), (:floating, "Floating"),
           (:v2, "V/2 bias"), (:v3, "V/3 bias")]

I_ideal_hrs = VREAD / (ROFF + RSENSE)
I_ideal_lrs = VREAD / (RON + RSENSE)

p_ratio = plot(xlabel = "Array size N (N × N)", ylabel = "I_meas(HRS) / I_ideal(HRS)",
               title = "Worst-Case Sneak Current Amplification", yscale = :log10,
               legend = :topleft, xticks = (sizes, string.(sizes)))
p_margin = plot(xlabel = "Array size N (N × N)", ylabel = "Read Margin (I_LRS - I_HRS) / I_LRS",
                title = "Sense Margin Collapse (All-1s Background)", legend = :bottomleft,
                xticks = (sizes, string.(sizes)), ylims = (-0.25, 1.05))

for (idx, (sc, lbl)) in enumerate(schemes)
    ratios = Float64[]
    margins = Float64[]
    for N in sizes
        # Worst-case HRS: all cells LRS except target (1,1) = HRS
        G_hrs = fill(1.0 / RON, N, N)
        G_hrs[1, 1] = 1.0 / ROFF
        G_lrs = fill(1.0 / RON, N, N)

        r_h = simulate(build_sneak_crossbar(G_hrs, 1, 1, sc), DCSweep(:Vw1, VREAD, VREAD, 1); sim = sim)
        r_l = simulate(build_sneak_crossbar(G_lrs, 1, 1, sc), DCSweep(:Vw1, VREAD, VREAD, 1); sim = sim)
        i_h = r_h["V(B1)"][end] / RSENSE
        i_l = r_l["V(B1)"][end] / RSENSE
        push!(ratios, max(i_h / I_ideal_hrs, 1e-3))
        push!(margins, (i_l - i_h) / max(i_l, 1e-12))
    end
    col = PALETTE[idx]
    plot!(p_ratio, sizes, ratios; color = col, marker = :circle, label = lbl)
    plot!(p_margin, sizes, margins; color = col, marker = :circle, label = lbl)
end
hline!(p_ratio, [1.0]; color = :black, linestyle = :dash, label = "Ideal (no sneak)")
hline!(p_margin, [0.0]; color = :black, linestyle = :dash, label = "Read failure")

# Panel C: 12×12 cell current heatmap under FLOATING scheme (worst-case HRS at (1,1))
Nmap = 12
G_map = fill(1.0 / RON, Nmap, Nmap)
G_map[1, 1] = 1.0 / ROFF
r_map = simulate(build_sneak_crossbar(G_map, 1, 1, :floating), DCSweep(:Vw1, VREAD, VREAD, 1); sim = sim)
vw = [r_map["V(W$i)"][end] for i in 1:Nmap]
vb = [r_map["V(B$j)"][end] for j in 1:Nmap]
I_cell_uA = [abs(vw[i] - vb[j]) * G_map[i, j] * 1e6 for i in 1:Nmap, j in 1:Nmap]
p_heat = heatmap(1:Nmap, 1:Nmap, log10.(max.(I_cell_uA, 1e-3));
                 yflip = true, color = :inferno,
                 xlabel = "Bit line (column)", ylabel = "Word line (row)",
                 title = "Floating 12×12: log₁₀|I_cell| (µA), HRS@(1,1)",
                 colorbar_title = "log₁₀(µA)")

# Panel D: Reconstruct a 6×6 stored pattern "H"-like under floating read
pat = Bool[
    1 0 0 0 0 1
    1 0 0 0 0 1
    1 1 1 1 1 1
    1 0 0 0 0 1
    1 0 0 0 0 1
    1 0 0 0 0 1
]
Gp = map(b -> b ? 1.0 / RON : 1.0 / ROFF, pat)
read_fl = zeros(size(pat))
for i in 1:size(pat, 1), j in 1:size(pat, 2)
    res = simulate(build_sneak_crossbar(Gp, i, j, :floating), DCSweep(Symbol("Vw$i"), VREAD, VREAD, 1); sim = sim)
    read_fl[i, j] = (res["V(B$j)"][end] / RSENSE) * 1e3
end
p_pat = heatmap(1:6, 1:6, read_fl; yflip = true, color = :viridis,
                xlabel = "Column", ylabel = "Row",
                title = "6×6 'H' Readout (Floating, mA) — Sneak Blur",
                colorbar_title = "I (mA)")

fig = plot(p_ratio, p_margin, p_heat, p_pat;
           layout = (2, 2), size = (1220, 860),
           plot_title = "Passive 0T1R Crossbar: Sneak-Path Currents & Bias Schemes (Jyce + Xyce)",
           plot_titlefontsize = 12)
save_fig(fig, "05_sneak_paths_bias_schemes.png")
