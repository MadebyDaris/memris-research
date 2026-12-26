# 04 - Memristor circuit topologies: series, anti-series, parallel & synaptic bridge.
#
# Run: julia --project=scripts examples/04_memristor_bridge_and_series_parallel.jl
#
# Explores composite memristor circuits built declaratively in Jyce:
# - Single device vs two in series (same polarity) vs anti-series (complementary)
# - Two in parallel
# - 4-memristor Wheatstone-like bridge producing bipolar (signed) output voltage!

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("04: Memristor series, parallel, anti-series & bridge topologies (Jyce)...")

sim = Simulator()
f, vamp = 1.0, 2.0
tstep, tstop = 2e-3, 2.0

topologies = [
    ("Single", () -> Circuit(
        RawCard(MEMRISTOR_SUBCKT_BIOLEK_3T),
        VoltageSource(:V1, :in, :gnd, Sine(0.0, vamp, f)),
        SubcircuitCall(:XM1, (:in, :gnd, :x1), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = 8e3, p = 2),
    )),
    ("Series (same polarity)", () -> Circuit(
        RawCard(MEMRISTOR_SUBCKT_BIOLEK_3T),
        VoltageSource(:V1, :in, :gnd, Sine(0.0, vamp, f)),
        SubcircuitCall(:XM1, (:in, :mid, :x1), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = 8e3, p = 2),
        SubcircuitCall(:XM2, (:mid, :gnd, :x2), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = 8e3, p = 2),
    )),
    ("Anti-series (complementary)", () -> Circuit(
        RawCard(MEMRISTOR_SUBCKT_BIOLEK_3T),
        VoltageSource(:V1, :in, :gnd, Sine(0.0, vamp, f)),
        SubcircuitCall(:XM1, (:in, :mid, :x1), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = 8e3, p = 2),
        SubcircuitCall(:XM2, (:gnd, :mid, :x2), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = 8e3, p = 2),
    )),
    ("Parallel (same polarity)", () -> Circuit(
        RawCard(MEMRISTOR_SUBCKT_BIOLEK_3T),
        VoltageSource(:V1, :in, :gnd, Sine(0.0, vamp, f)),
        SubcircuitCall(:XM1, (:in, :gnd, :x1), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = 8e3, p = 2),
        SubcircuitCall(:XM2, (:in, :gnd, :x2), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = 8e3, p = 2),
    )),
]

p_iv = plot(xlabel = "Voltage V (V)", ylabel = "Current I (mA)",
            title = "Composite I–V Characteristics (last cycle)", legend = :topleft)
p_x = plot(xlabel = "Time (s)", ylabel = "State x",
           title = "Anti-Series Complementary States x₁ vs x₂", legend = :right, ylims = (-0.02, 1.05))

for (k, (lbl, builder)) in enumerate(topologies)
    ckt = builder()
    outs = [:in, :x1, branch_current(:V1)]
    if lbl == "Anti-series (complementary)"
        push!(outs, :x2)
    end
    res = simulate(ckt, Transient(tstep, tstop; uic = true); outputs = outs, sim = sim)
    t = times(res)
    v = res["V(IN)"]
    i = -res["I(V1)"]
    mask = t .>= 1.0
    plot!(p_iv, v[mask], i[mask] .* 1e3; color = PALETTE[k], label = lbl)
    if lbl == "Anti-series (complementary)"
        plot!(p_x, t[2:end], res["V(X1)"][2:end]; color = PALETTE[1], label = "M1 state x₁")
        plot!(p_x, t[2:end], res["V(X2)"][2:end]; color = PALETTE[2], linestyle = :dash, label = "M2 state x₂ (reversed)")
    end
end

# 4-Memristor Wheatstone-like synaptic bridge (Kim et al.) for signed weights
bridge_weights = [
    ("Positive (+w)",  2e3, 14e3, 14e3, 2e3),
    ("Zero (balanced)", 8e3,  8e3,  8e3, 8e3),
    ("Negative (-w)", 14e3,  2e3,  2e3, 14e3),
    ("Asymmetric",     4e3, 12e3, 10e3, 6e3),
]

p_bt = plot(xlabel = "Time (s)", ylabel = "V_diff = V(A) - V(B) (V)",
            title = "4-Memristor Bridge Differential Output", legend = :topright)
p_bv = plot(xlabel = "Input V_in (V)", ylabel = "Output V_diff (V)",
            title = "Signed Weight Transfer Curve (V_diff vs V_in)", legend = :topleft)

for (k, (lbl, r1, r2, r3, r4)) in enumerate(bridge_weights)
    ckt = Circuit(
        RawCard(MEMRISTOR_SUBCKT_BIOLEK_3T),
        VoltageSource(:V1, :in, :gnd, Sine(0.0, 1.5, 2.0)),
        SubcircuitCall(:XM1, (:in, :na, :x1), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = r1, p = 2),
        SubcircuitCall(:XM2, (:na, :gnd, :x2), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = r2, p = 2),
        SubcircuitCall(:XM3, (:in, :nb, :x3), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = r3, p = 2),
        SubcircuitCall(:XM4, (:nb, :gnd, :x4), :mem_biolek; Ron = 100, Roff = 16e3, Rinit = r4, p = 2);
        title = "Memristor bridge: $lbl",
    )
    res = simulate(ckt, Transient(1e-3, 1.0; uic = true);
                   outputs = [:in, :na, :nb], sim = sim)
    t = times(res)
    vin = res["V(IN)"]
    vdiff = res["V(NA)"] .- res["V(NB)"]
    col = PALETTE[k]
    plot!(p_bt, t, vdiff; color = col, label = lbl)
    plot!(p_bv, vin, vdiff; color = col, label = lbl)
end

fig = plot(p_iv, p_x, p_bt, p_bv;
           layout = (2, 2), size = (1220, 820),
           plot_title = "Composite Memristor Topologies & Signed Synaptic Bridge (Jyce + Xyce)",
           plot_titlefontsize = 12)
save_fig(fig, "04_memristor_topologies.png")
