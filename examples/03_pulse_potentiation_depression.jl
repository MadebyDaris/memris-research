# 03 - Synaptic plasticity: LTP/LTD pulse trains on a threshold memristor.
#
# Run: julia --project=scripts examples/03_pulse_potentiation_depression.jl
#
# Builds piecewise-linear (PWL) SET/READ/RESET pulse trains in Jyce to drive a
# threshold memristor through long-term potentiation (LTP) and long-term
# depression (LTD), verifying that small read pulses do not disturb the state.

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("03: Synaptic LTP/LTD pulse train simulation (Jyce)...")

function build_ltp_ltd_pwl(n_pulses::Int, v_write::Float64;
                           v_read = 0.25, t_pw = 20e-3, t_gap = 10e-3, tr = 0.5e-3)
    pts = Tuple{Float64,Float64}[(0.0, 0.0)]
    t = 0.0
    read_times = Float64[]
    push_pulse!(amp, dur) = begin
        push!(pts, (t + tr, amp))
        push!(pts, (t + tr + dur, amp))
        push!(pts, (t + 2tr + dur, 0.0))
        t += 2tr + dur + t_gap
    end
    # LTP: positive SET pulses interleaved with small READ pulses
    for _ in 1:n_pulses
        push_pulse!(v_write, t_pw)
        push!(read_times, t + tr + t_pw / 2)
        push_pulse!(v_read, t_pw)
    end
    # LTD: negative RESET pulses interleaved with small READ pulses
    for _ in 1:n_pulses
        push_pulse!(-v_write, t_pw)
        push!(read_times, t + tr + t_pw / 2)
        push_pulse!(v_read, t_pw)
    end
    return PWL(pts), t, read_times
end

sim = Simulator()
n_pulses = 15
amps = [0.6, 0.8, 1.0, 1.2, 1.5]

p_v = nothing
p_g = plot(xlabel = "Time (s)", ylabel = "Conductance G (µS)",
           title = "LTP / LTD Conductance Trajectory", legend = :topright)
p_x = plot(xlabel = "Pulse index", ylabel = "Measured Conductance (µS)",
           title = "Non-Volatile Weight Update (Read after each pulse)",
           legend = :topright)
p_r = plot(xlabel = "Time (s)", ylabel = "State x",
           title = "State Stability During Sub-Threshold Reads",
           legend = :topright, ylims = (-0.02, 1.05))

for (k, vw) in enumerate(amps)
    pwl, tstop, rtimes = build_ltp_ltd_pwl(n_pulses, vw)
    ckt = Circuit(
        RawCard(MEMRISTOR_SUBCKT_THRESHOLD),
        VoltageSource(:V1, :in, :gnd, pwl),
        SubcircuitCall(:XM1, (:in, :gnd, :xstate), :mem_vth;
                       Ron = 1e3, Roff = 50e3, x0 = 0.05, vth = 0.4, k = 1.6);
        title = "Synaptic LTP/LTD Vw=$(vw) V",
    )
    res = simulate(ckt, Transient(1e-3, tstop; maxstep = 1e-3, uic = true);
                   outputs = [:in, :xstate, branch_current(:V1)], sim = sim)
    t = times(res)
    v = res["V(IN)"]
    x = clamp.(res["V(XSTATE)"], 0.0, 1.0)
    G_uS = (1.0 ./ (1e3 .* x .+ 50e3 .* (1.0 .- x))) .* 1e6

    col = PALETTE[mod1(k, length(PALETTE))]
    lbl = @sprintf("V_write = ±%.1f V", vw)
    if k == 3
        global p_v = plot(t, v; color = PALETTE[1], xlabel = "Time (s)", ylabel = "Voltage (V)",
                          title = "Drive Waveform: SET / READ / RESET (V_w = ±1.0 V)", legend = false)
        hline!(p_v, [0.4, -0.4]; color = PALETTE[4], linestyle = :dash)
    end
    plot!(p_g, t, G_uS; color = col, label = lbl)
    plot!(p_r, t, x; color = col, label = lbl)

    # Sample conductance at each read pulse midpoint
    g_reads = [G_uS[argmin(abs.(t .- rt))] for rt in rtimes]
    plot!(p_x, 1:length(g_reads), g_reads; color = col, marker = :circle, markersize = 3.5, label = lbl)
end
vline!(p_x, [n_pulses + 0.5]; color = :black, linestyle = :dash, label = "LTP → LTD")

fig = plot(p_v, p_g, p_r, p_x;
           layout = (2, 2), size = (1220, 820),
           plot_title = "Threshold Memristor Synaptic Plasticity: LTP/LTD Pulse Trains (Jyce)",
           plot_titlefontsize = 12)
save_fig(fig, "03_synaptic_ltp_ltd.png")
