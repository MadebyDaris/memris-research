# 13 - High-frequency AC bandwidth & transient RC settling of parasitic crossbars.
#
# Run: julia --project=scripts examples/13_crossbar_ac_parasitics.jl
#
# Uses Jyce's `ACSweep` and `Transient` with wire resistance r_w, wire
# capacitance C_w, and crosspoint parasitic capacitance C_p to show how array
# size N limits maximum operating frequency (-3 dB bandwidth) and step settling.

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("13: Crossbar AC frequency response & RC settling vs size (Jyce)...")

function make_parasitic_crossbar(N::Int; rw = 10.0, cw = 20e-15, cp = 0.2e-15,
                                 rm = 10e3, rload = 50.0, ac_mode = true)
    ckt = Circuit(; title = "$(N)x$(N) parasitic RC crossbar")
    rn(i, j) = Symbol("r$(i)_$(j)")
    cn(i, j) = Symbol("c$(i)_$(j)")
    for i in 1:N
        if ac_mode
            add!(ckt, VoltageSource(Symbol("VW$i"), rn(i, 1), :gnd, DC(0.0), AC(1.0)))
        else
            add!(ckt, VoltageSource(Symbol("VW$i"), rn(i, 1), :gnd,
                                    Pulse(0.0, 0.2; delay = 0.05e-9, rise = 0.02e-9,
                                          fall = 0.02e-9, width = 5e-9, period = 10e-9)))
        end
        for j in 1:(N - 1)
            add!(ckt, Resistor(Symbol("RW$(i)_$(j)"), rn(i, j), rn(i, j + 1), rw))
        end
        for j in 1:N
            add!(ckt, Capacitor(Symbol("CW$(i)_$(j)"), rn(i, j), :gnd, cw))
        end
    end
    for j in 1:N
        for i in 1:(N - 1)
            add!(ckt, Resistor(Symbol("RC$(i)_$(j)"), cn(i, j), cn(i + 1, j), rw))
        end
        for i in 1:N
            add!(ckt, Capacitor(Symbol("CB$(i)_$(j)"), cn(i, j), :gnd, cw))
        end
        add!(ckt, Resistor(Symbol("RL$j"), cn(N, j), :gnd, rload))
    end
    for i in 1:N, j in 1:N
        add!(ckt, Resistor(Symbol("RM$(i)_$(j)"), rn(i, j), cn(i, j), rm))
        add!(ckt, Capacitor(Symbol("CP$(i)_$(j)"), rn(i, j), cn(i, j), cp))
    end
    output!(ckt, ac_mode ? vdb(cn(N, N)) : voltage(cn(N, N)))
    ac_mode && output!(ckt, vphase(cn(N, N)))
    return ckt
end

function unwrap_deg(ph::AbstractVector)
    out = copy(Float64.(ph))
    for k in 2:length(out)
        while out[k] - out[k-1] > 180.0
            out[k] -= 360.0
        end
        while out[k] - out[k-1] < -180.0
            out[k] += 360.0
        end
    end
    return out
end

sim = Simulator()
sizes = [4, 8, 12, 16, 24]
bw_ghz = Float64[]

p_mag = plot(xscale = :log10, xlabel = "Frequency (Hz)", ylabel = "Normalized |V_out| (dB)",
             title = "AC Magnitude Response (Far Corner Column)", legend = :bottomleft)
p_ph = plot(xscale = :log10, xlabel = "Frequency (Hz)", ylabel = "Unwrapped Phase (deg)",
            title = "AC Phase Response (Far Corner Column)", legend = :bottomleft)
p_tr = plot(xlabel = "Time (ns)", ylabel = "Normalized V_out (far corner)",
            title = "Transient Step Settling (RC Delay)", legend = :bottomright,
            xlims = (0.0, 0.65))

for (k, N) in enumerate(sizes)
    col = PALETTE[k]
    # AC sweep
    ckt_ac = make_parasitic_crossbar(N; ac_mode = true)
    rac = simulate(ckt_ac, ACSweep(1e7, 5e11; kind = :dec, points = 30); sim = sim)
    f = rac["FREQ"]
    mag = rac["VDB(C$(N)_$(N))"]
    ph = unwrap_deg(rac["VP(C$(N)_$(N))"])
    mag_norm = mag .- mag[1]
    plot!(p_mag, f, mag_norm; color = col, label = "$(N)×$(N)")
    plot!(p_ph, f, ph; color = col, label = "$(N)×$(N)")

    # Estimate -3 dB bandwidth (rolling off below DC gain)
    k3 = findfirst(<=(-3.0), mag_norm)
    push!(bw_ghz, k3 === nothing ? NaN : f[k3] / 1e9)

    # Transient step
    ckt_tr = make_parasitic_crossbar(N; ac_mode = false)
    rtr = simulate(ckt_tr, Transient(0.005e-9, 0.65e-9; maxstep = 0.005e-9); sim = sim)
    t_ns = times(rtr) .* 1e9
    vout = rtr["V(C$(N)_$(N))"]
    vnorm = vout ./ max(vout[end], 1e-12)
    plot!(p_tr, t_ns, vnorm; color = col, label = "$(N)×$(N)")
end
hline!(p_mag, [-3.0]; color = :gray, linestyle = :dash, label = "-3 dB")

valid = .!isnan.(bw_ghz)
p_bw = plot(sizes[valid], bw_ghz[valid]; xscale = :log2, yscale = :log10,
            marker = :circle, markersize = 6, color = PALETTE[4], legend = false,
            xticks = (sizes, string.(sizes)),
            xlabel = "Array size N (N × N)", ylabel = "-3 dB Bandwidth (GHz)",
            title = "Speed Limit: -3 dB Bandwidth vs Crossbar Size")

fig = plot(p_mag, p_ph, p_bw, p_tr;
           layout = (2, 2), size = (1240, 840),
           plot_title = "Crossbar RC Parasitics: AC Bandwidth & Step Response vs Size (Jyce)",
           plot_titlefontsize = 12)
save_fig(fig, "13_crossbar_ac_bandwidth.png")
