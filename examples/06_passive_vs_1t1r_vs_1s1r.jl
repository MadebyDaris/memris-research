# 06 - Cell architecture showdown: 0T1R (passive) vs 1T1R (NMOS) vs 1S1R (sinh selector).
#
# Run: julia --project=scripts examples/06_passive_vs_1t1r_vs_1s1r.jl
#
# Compares three crossbar cell technologies directly in Jyce:
#   - 0T1R: bare memristor (no selector)
#   - 1T1R: level-1 NMOS access transistor (Model + MOSFET)
#   - 1S1R: nonlinear exponential/sinh selector (Behavioral source)
# Sweeps array size N (worst-case sneak readout) and 1T1R gate voltage VG.

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("06: 0T1R vs 1T1R vs 1S1R architecture comparison (Jyce)...")

const RON = 1e3
const ROFF = 100e3
const VREAD = 0.6
const RSENSE = 50.0
const IS_SEL = 2e-6
const VS_SEL = 0.10

function build_arch_crossbar(G::AbstractMatrix, ti::Int, tj::Int, arch::Symbol; vg = 1.5, scheme = :floating)
    N, M = size(G)
    ckt = Circuit(; title = "$(N)x$(M) $arch readout")
    if arch == :t1r1
        add!(ckt, Model(:nacc, :NMOS; LEVEL = 1, KP = 200e-6, VTO = 0.4))
    end
    for i in 1:N
        if i == ti
            add!(ckt, VoltageSource(Symbol("Vw$i"), Symbol("w$i"), :gnd, DC(VREAD)))
        elseif scheme == :floating
            add!(ckt, Resistor(Symbol("Rfw$i"), Symbol("w$i"), :gnd, 1e9))
        else
            add!(ckt, VoltageSource(Symbol("Vw$i"), Symbol("w$i"), :gnd, DC(0.0)))
        end
        if arch == :t1r1
            add!(ckt, VoltageSource(Symbol("Vg$i"), Symbol("g$i"), :gnd, DC(i == ti ? vg : 0.0)))
        end
    end
    for j in 1:M
        if j == tj
            add!(ckt, Resistor(Symbol("Rs$j"), Symbol("b$j"), :gnd, RSENSE))
        elseif scheme == :floating
            add!(ckt, Resistor(Symbol("Rfb$j"), Symbol("b$j"), :gnd, 1e9))
        else
            add!(ckt, VoltageSource(Symbol("Vb$j"), Symbol("b$j"), :gnd, DC(0.0)))
        end
    end
    for i in 1:N, j in 1:M
        w, b = Symbol("w$i"), Symbol("b$j")
        if arch == :t0r1
            add!(ckt, Resistor(Symbol("R$(i)_$(j)"), w, b, 1.0 / G[i, j]))
        elseif arch == :t1r1
            m = Symbol("m$(i)_$(j)")
            add!(ckt, MOSFET(Symbol("M$(i)_$(j)"), w, Symbol("g$i"), m, :gnd, :nacc; w = 2e-6, l = 0.32e-6))
            add!(ckt, Resistor(Symbol("R$(i)_$(j)"), m, b, 1.0 / G[i, j]))
        elseif arch == :s1r1
            m = Symbol("m$(i)_$(j)")
            # Bidirectional sinh selector: high resistance below ~0.3 V, conductive above
            add!(ckt, Behavioral(Symbol("BS$(i)_$(j)"), w, m;
                                 i = @sprintf("%.6e*sinh(V(%s,%s)/%.6e)", IS_SEL, w, m, VS_SEL)))
            add!(ckt, Resistor(Symbol("R$(i)_$(j)"), m, b, 1.0 / G[i, j]))
        end
    end
    output!(ckt, voltage(Symbol("b$tj")), branch_current(Symbol("Vw$ti")))
    return ckt
end

# Panel A: Single-cell I-V curves for 0T1R, 1T1R (ON/OFF), and 1S1R
sim = Simulator()
vs_sweep = DCSweep(:V1, -0.8, 0.8, 0.02)
p_cell = plot(xlabel = "Cell Voltage V (V)", ylabel = "Current |I| (A)", yscale = :log10,
              title = "Single-Cell Selectivity (LRS = 1 kΩ)", legend = :bottomright,
              ylims = (1e-10, 1e-2))

single_specs = [
    ("0T1R (LRS)", () -> Circuit(VoltageSource(:V1, :a, :gnd, DC(0)), Resistor(:R1, :a, :gnd, RON))),
    ("1T1R (ON, Vg=1.5V)", () -> Circuit(
        Model(:nacc, :NMOS; LEVEL = 1, KP = 200e-6, VTO = 0.4),
        VoltageSource(:V1, :a, :gnd, DC(0)),
        VoltageSource(:VG, :g, :gnd, DC(1.5)),
        MOSFET(:M1, :a, :g, :m, :gnd, :nacc; w = 2e-6, l = 0.32e-6),
        Resistor(:R1, :m, :gnd, RON))),
    ("1T1R (OFF, Vg=0V)", () -> Circuit(
        Model(:nacc, :NMOS; LEVEL = 1, KP = 200e-6, VTO = 0.4),
        VoltageSource(:V1, :a, :gnd, DC(0)),
        VoltageSource(:VG, :g, :gnd, DC(0.0)),
        MOSFET(:M1, :a, :g, :m, :gnd, :nacc; w = 2e-6, l = 0.32e-6),
        Resistor(:R1, :m, :gnd, RON))),
    ("1S1R (sinh selector)", () -> Circuit(
        VoltageSource(:V1, :a, :gnd, DC(0)),
        Behavioral(:B1, :a, :m; i = @sprintf("%.6e*sinh(V(a,m)/%.6e)", IS_SEL, VS_SEL)),
        Resistor(:R1, :m, :gnd, RON))),
]

for (k, (lbl, builder)) in enumerate(single_specs)
    res = simulate(builder(), vs_sweep; outputs = [:a, branch_current(:V1)], sim = sim)
    plot!(p_cell, res["V(A)"], max.(abs.(res["I(V1)"]), 1e-10); color = PALETTE[k], label = lbl)
end

# Panel B & C: Worst-case read margin & active power vs array size N
sizes = [2, 4, 8, 12, 16, 20]
archs = [(:t0r1, "0T1R (passive)"), (:t1r1, "1T1R (NMOS)"), (:s1r1, "1S1R (sinh)")]

p_margin = plot(xlabel = "Array size N (N × N)", ylabel = "Read Margin (I_LRS - I_HRS) / I_LRS",
                title = "Worst-Case Read Margin (Floating Read)", legend = :bottomleft,
                xticks = (sizes, string.(sizes)), ylims = (-0.05, 1.05))
p_pwr = plot(xlabel = "Array size N (N × N)", ylabel = "Wordline Power (µW)",
             title = "Total Read Power (All-LRS Background)", yscale = :log10,
             legend = :topleft, xticks = (sizes, string.(sizes)))

for (k, (arch, lbl)) in enumerate(archs)
    margins = Float64[]
    pwrs = Float64[]
    for N in sizes
        G_hrs = fill(1.0 / RON, N, N); G_hrs[1, 1] = 1.0 / ROFF
        G_lrs = fill(1.0 / RON, N, N)
        r_h = simulate(build_arch_crossbar(G_hrs, 1, 1, arch), DCSweep(:Vw1, VREAD, VREAD, 1); sim = sim)
        r_l = simulate(build_arch_crossbar(G_lrs, 1, 1, arch), DCSweep(:Vw1, VREAD, VREAD, 1); sim = sim)
        i_h = r_h["V(B1)"][end] / RSENSE
        i_l = r_l["V(B1)"][end] / RSENSE
        push!(margins, (i_l - i_h) / max(i_l, 1e-12))
        push!(pwrs, abs(r_l["I(VW1)"][end]) * VREAD * 1e6)
    end
    plot!(p_margin, sizes, margins; color = PALETTE[k], marker = :circle, label = lbl)
    plot!(p_pwr, sizes, max.(pwrs, 1e-3); color = PALETTE[k], marker = :square, label = lbl)
end

# Panel D: 1T1R gate voltage VG sweep on an 8×8 array (LRS vs HRS target cell)
vgs = range(0.2, 2.2, length = 21)
N8 = 8
G_h8 = fill(1.0 / RON, N8, N8); G_h8[1, 1] = 1.0 / ROFF
G_l8 = fill(1.0 / RON, N8, N8)
il_vg = Float64[]
ih_vg = Float64[]
for vg in vgs
    rh = simulate(build_arch_crossbar(G_h8, 1, 1, :t1r1; vg = vg), DCSweep(:Vw1, VREAD, VREAD, 1); sim = sim)
    rl = simulate(build_arch_crossbar(G_l8, 1, 1, :t1r1; vg = vg), DCSweep(:Vw1, VREAD, VREAD, 1); sim = sim)
    push!(ih_vg, rh["V(B1)"][end] / RSENSE * 1e6)
    push!(il_vg, rl["V(B1)"][end] / RSENSE * 1e6)
end
p_vg = plot(vgs, il_vg; color = PALETTE[1], marker = :circle, markersize = 3.5,
            xlabel = "Gate Voltage V_G (V)", ylabel = "Sensed Current (µA)",
            title = "1T1R 8×8 Readout vs Wordline V_G", label = "Target LRS (1 kΩ)", legend = :topleft)
plot!(p_vg, vgs, ih_vg; color = PALETTE[2], marker = :diamond, markersize = 3.5,
      label = "Target HRS (100 kΩ)")
vline!(p_vg, [0.4]; color = :black, linestyle = :dash, label = "V_TO = 0.4 V")

fig = plot(p_cell, p_margin, p_pwr, p_vg;
           layout = (2, 2), size = (1220, 840),
           plot_title = "Cell Architecture Comparison: 0T1R vs 1T1R vs 1S1R (Jyce + Xyce)",
           plot_titlefontsize = 12)
save_fig(fig, "06_arch_0t1r_1t1r_1s1r.png")
