# 01 - Single memristor pinched hysteresis across excitation frequencies & amplitudes.
#
# Run: julia --project=scripts examples/01_single_memristor_frequency.jl
#
# Demonstrates Chua's classic fingerprint of a memristor using Jyce's `sweep`:
# the pinched hysteresis loop shrinks toward a straight line as drive frequency
# increases (loop area scales roughly as 1/f), while state x(t) and resistance R(t)
# oscillate with diminishing amplitude.

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("01: Single memristor frequency & amplitude sweep (Jyce)...")

freqs = [0.5, 1.0, 2.0, 5.0, 10.0, 25.0]
vamp = 0.9
n_cycles = 2

p_iv = plot(xlabel = "Voltage V (V)", ylabel = "Current I (mA)",
            title = "Pinched Hysteresis vs Frequency (V₀ = $(vamp) V)",
            legend = :topleft)
p_x  = plot(xlabel = "Normalized time (t / T)", ylabel = "State x = w/D",
            title = "Internal State Trajectory (last cycle)",
            legend = :bottomright, ylims = (-0.02, 1.05))
p_r  = plot(xlabel = "Normalized time (t / T)", ylabel = "Resistance R (kΩ)",
            title = "Instantaneous Resistance (last cycle)",
            legend = :topright)

areas = Float64[]
sim = Simulator()

for (idx, f) in enumerate(freqs)
    T = 1.0 / f
    tstop = n_cycles * T
    tstep = T / 400
    ckt = Circuit(
        RawCard(MEMRISTOR_SUBCKT_BIOLEK_3T),
        VoltageSource(:V1, :in, :gnd, Sine(0.0, vamp, f)),
        SubcircuitCall(:XM1, (:in, :gnd, :xstate), :mem_joglekar;
                       Ron = 100, Roff = 16e3, Rinit = 11e3, p = 1);
        title = "Biolek memristor f=$(f) Hz",
    )
    res = simulate(ckt, Transient(tstep, tstop; uic = true);
                   outputs = [:in, :xstate, branch_current(:V1)], sim = sim)
    t = times(res)
    v = res["V(IN)"]
    i = -res["I(V1)"]
    x = clamp.(res["V(XSTATE)"], 0.0, 1.0)
    r = (100.0 .* x .+ 16e3 .* (1.0 .- x)) ./ 1e3

    # Keep the last cycle for clean steady-state comparison
    mask = t .>= (n_cycles - 1) * T
    tc = (t[mask] .- (n_cycles - 1) * T) ./ T
    vc, ic, xc, rc = v[mask], i[mask], x[mask], r[mask]
    push!(areas, loop_area(vc, ic))

    col = PALETTE[mod1(idx, length(PALETTE))]
    lbl = @sprintf("%.1f Hz", f)
    plot!(p_iv, vc, ic .* 1e3; color = col, label = lbl)
    plot!(p_x, tc, xc; color = col, label = lbl)
    plot!(p_r, tc, rc; color = col, label = lbl)
end
scatter!(p_iv, [0.0], [0.0]; color = :black, markersize = 4, label = "pinch (0,0)")

# Panel 4: Loop area vs frequency on log-log axes with 1/f guide
p_area = plot(freqs, areas .* 1e3; xscale = :log10, yscale = :log10,
              marker = :circle, markersize = 6, color = PALETTE[1],
              xlabel = "Frequency f (Hz)", ylabel = "Loop area (mW)",
              title = "Loop Area Collapse (∝ 1/f)", legend = :bottomleft,
              label = "Xyce (Jyce)")
fref = 10 .^ range(log10(minimum(freqs)), log10(maximum(freqs)), length = 60)
c0 = areas[3] * freqs[3]
plot!(p_area, fref, (c0 ./ fref) .* 1e3; color = :black, linestyle = :dash, label = "∝ 1/f guide")

fig = plot(p_iv, p_area, p_x, p_r;
           layout = (2, 2), size = (1180, 820),
           plot_title = "Single Memristor: Frequency Scaling of Pinched Hysteresis (Jyce + Xyce)",
           plot_titlefontsize = 12)
save_fig(fig, "01_pinched_hysteresis_freq.png")
