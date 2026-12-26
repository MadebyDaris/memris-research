# 09 - Dynamic transient programming & readout of a 3×3 memristor crossbar.
#
# Run: julia --project=scripts examples/09_dynamic_memristor_crossbar.jl
#
# Instead of static resistors, every crosspoint is an actual dynamic threshold
# memristor subcircuit with its own state node x_ij(t)! Applies sequential write
# pulses to program a target diagonal+corner pattern, waits for settling, and
# performs a simultaneous multi-row read pulse to verify MVM readout.

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("09: Dynamic 3×3 memristor crossbar program & read (Jyce)...")

N = 3
# Target binary pattern: identity matrix + (1,3)
target = Bool[
    1 0 1
    0 1 0
    0 0 1
]

# Build time schedule:
#   - Write phase: one (row i, col j) cell pulsed at a time (0..9 slots of 60 ms)
#     Selected row gets +V_set (for 1) or 0 V (already low at x0=0.05)
#     Unselected rows get 0 V, selected col gets -V_set/2? Even simpler:
#     half-select biasing: row = +V_w, col = -V_w => across target = 2*V_w > vth;
#     half-selected = V_w < vth (NO disturb!), unselected = 0 V!
V_HALF = 0.55     # < vth = 0.75 V, but 2 * 0.55 = 1.10 V > vth!
V_TH = 0.75
V_READ = 0.30     # well below vth
T_SLOT = 80e-3
T_PULSE = 55e-3
TR = 2e-3

row_pts = [Tuple{Float64,Float64}[(0.0, 0.0)] for _ in 1:N]
col_pts = [Tuple{Float64,Float64}[(0.0, 0.0)] for _ in 1:N]

slot = 0
for i in 1:N, j in 1:N
    target[i, j] || continue
    t0 = slot * T_SLOT
    # Target cell (i, j) gets +V_HALF on row i and -V_HALF on col j (with explicit 0 V guard points)
    push!(row_pts[i], (t0, 0.0), (t0 + TR, V_HALF), (t0 + TR + T_PULSE, V_HALF), (t0 + 2TR + T_PULSE, 0.0))
    push!(col_pts[j], (t0, 0.0), (t0 + TR, -V_HALF), (t0 + TR + T_PULSE, -V_HALF), (t0 + 2TR + T_PULSE, 0.0))
    global slot += 1
end

# Final read phase: read each row one by one, columns at 0 V
t_read_start = slot * T_SLOT + 20e-3
read_midpoints = Float64[]
for r in 1:N
    t0 = t_read_start + (r - 1) * T_SLOT
    push!(row_pts[r], (t0, 0.0), (t0 + TR, V_READ), (t0 + TR + T_PULSE, V_READ), (t0 + 2TR + T_PULSE, 0.0))
    push!(read_midpoints, t0 + TR + T_PULSE / 2)
end
tstop = t_read_start + N * T_SLOT

# Ensure every PWL ends cleanly at tstop
for i in 1:N
    row_pts[i][end][1] < tstop && push!(row_pts[i], (tstop, 0.0))
    col_pts[i][end][1] < tstop && push!(col_pts[i], (tstop, 0.0))
    sort!(row_pts[i], by = first)
    sort!(col_pts[i], by = first)
end

ckt = Circuit(RawCard(MEMRISTOR_SUBCKT_THRESHOLD); title = "Dynamic 3×3 memristor crossbar")
for i in 1:N
    add!(ckt, VoltageSource(Symbol("VW$i"), Symbol("w$i"), :gnd, PWL(row_pts[i])))
    add!(ckt, VoltageSource(Symbol("VB$i"), Symbol("b$i"), :gnd, PWL(col_pts[i])))
    output!(ckt, voltage(Symbol("w$i")), branch_current(Symbol("VB$i")))
end
for i in 1:N, j in 1:N
    xs = Symbol("x$(i)_$(j)")
    add!(ckt, SubcircuitCall(Symbol("XM$(i)_$(j)"), (Symbol("w$i"), Symbol("b$j"), xs), :mem_vth;
                             Ron = 1e3, Roff = 50e3, x0 = 0.05, vth = V_TH, k = 38.0))
    output!(ckt, voltage(xs))
end

res = simulate(ckt, Transient(1e-3, tstop; maxstep = 1e-3, uic = true))
t = times(res)

# Panel A: Row write/read voltages
p_v = plot(xlabel = "Time (s)", ylabel = "Wordline Voltage (V)",
           title = "Half-Select Write & Read Waveforms (V_th = $(V_TH) V)", legend = :topright)
for i in 1:N
    plot!(p_v, t, res["V(W$i)"]; color = PALETTE[i], label = "Row $i")
end
vline!(p_v, [t_read_start]; color = :black, linestyle = :dash, label = "Read phase")

# Panel B: Every memristor's internal state x_ij(t)
p_x = plot(xlabel = "Time (s)", ylabel = "State x_ij",
           title = "Dynamic State Evolution of All 9 Memristors", legend = :outerright,
           ylims = (-0.02, 1.05))
cidx = 1
for i in 1:N, j in 1:N
    ls = target[i, j] ? :solid : :dash
    plot!(p_x, t, res["V(X$(i)_$(j))"];
          color = PALETTE[mod1(cidx, length(PALETTE))], linestyle = ls,
          label = "($i,$j) $(target[i,j] ? "SET" : "keep")")
    global cidx += 1
end
vline!(p_x, [t_read_start]; color = :black, linestyle = :dash, label = "")

# Panel C: Programmed conductance map (end of simulation)
G_final_uS = [1e6 / (1e3 * clamp(res["V(X$(i)_$(j))"][end], 0, 1) + 50e3 * (1 - clamp(res["V(X$(i)_$(j))"][end], 0, 1)))
              for i in 1:N, j in 1:N]
p_g = heatmap(1:N, 1:N, G_final_uS; yflip = true, color = :viridis,
              xticks = 1:N, yticks = 1:N,
              xlabel = "Bit line (column)", ylabel = "Word line (row)",
              title = "Final Programmed Conductance (µS)", colorbar_title = "µS")
for i in 1:N, j in 1:N
    annotate!(p_g, j, i, text(@sprintf("%.0f µS\n(%s)", G_final_uS[i, j], target[i, j] ? "1" : "0"), 9, :white))
end

# Panel D: Bit-line readout current matrix (measured at read midpoints)
I_read_uA = zeros(N, N)
for r in 1:N
    idx = argmin(abs.(t .- read_midpoints[r]))
    for j in 1:N
        I_read_uA[r, j] = res["I(VB$j)"][idx] * 1e6
    end
end
p_i = heatmap(1:N, 1:N, I_read_uA; yflip = true, color = :plasma,
              xticks = 1:N, yticks = 1:N,
              xlabel = "Bit line (column)", ylabel = "Read row",
              title = "Measured Read Current Matrix (µA)", colorbar_title = "µA")
for i in 1:N, j in 1:N
    annotate!(p_i, j, i, text(@sprintf("%.1f", I_read_uA[i, j]), 10, :white))
end

fig = plot(p_v, p_x, p_g, p_i;
           layout = (2, 2), size = (1260, 840),
           plot_title = "Dynamic 3×3 Memristor Crossbar: Half-Select Programming & Readout (Jyce)",
           plot_titlefontsize = 12)
save_fig(fig, "09_dynamic_memristor_crossbar.png")
