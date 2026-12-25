# Stage 0.3 and 0.4 figures: window test over 10^4 cycles, and silent no-op writes.
#
#   julia --project=MemristorODE scripts/stage0_checks.jl        (from memristor-sota/)
#   NCYC=100 julia --project=MemristorODE scripts/stage0_checks.jl   (quick run)
#
# Part 1 simulates and writes every number to results/stage0/*.csv.
# Part 2 reads only those CSV files and draws results/stage0/*.png.

using MemristorODE
using DelimitedFiles
using Printf

const NCYC = parse(Int, get(ENV, "NCYC", "10000"))   # cycles for the window test
const OUT = joinpath(@__DIR__, "..", "results", "stage0")
mkpath(OUT)

swing(v) = maximum(v) - minimum(v)
writecsv(name, header, cols...) = open(joinpath(OUT, name), "w") do io
    println(io, join(header, ","))
    writedlm(io, hcat(cols...), ',')
end
readcsv(name) = readdlm(joinpath(OUT, name), ',', Float64; header = true)[1]

# ---------------------------------------------------------------- Part 1: simulate

# 0.3 window test. 1 MHz, 1 V sine: each half-cycle is long enough to drive the
# :none state all the way to the bound, so every cycle hits both bounds.
const WINDOWS = (:none, :biolek, :kvatinsky, :joglekar)
let f = 1e6, T = 1 / f
    summary = Any[]
    for w in WINDOWS
        ext, cb = state_extrema_tracker()
        t0 = time()
        r = simulate_vteam(VTEAMParams(window = w), (0.0, NCYC * T), t -> sin(2π * f * t);
                           saveat = range((NCYC - 1) * T, NCYC * T, length = 2001),
                           dtmax = T / 50, maxiters = 10^8, callback = cb)
        el = time() - t0
        @printf("%-10s %-8s %6.1f s  steps %8d  min %+.2e  max-1 %+.2e  last-cycle swing %.6f\n",
                w, r.sol.retcode, el, r.sol.stats.naccept, ext[1], ext[2] - 1, swing(r.x))
        writecsv("window_$(w)_last_cycle.csv", ("t_s", "V", "x", "I_A"),
                 (r.t .- (NCYC - 1) * T), r.V, r.x, r.I)
        push!(summary, (w, string(r.sol.retcode), ext[1], ext[2], swing(r.x), el))
    end
    open(joinpath(OUT, "window_summary.csv"), "w") do io
        println(io, "window,retcode,x_min,x_max,last_cycle_swing,seconds,cycles")
        for s in summary
            println(io, join((s..., NCYC), ","))
        end
    end
end

# Threshold model (Biolek window), 1 kHz so its half-cycles saturate too.
let f = 1e3, T = 1 / f
    ext, cb = state_extrema_tracker()
    r = simulate_memristor(ThresholdParams(), (0.0, NCYC * T), t -> sin(2π * f * t);
                           saveat = range((NCYC - 1) * T, NCYC * T, length = 2001),
                           dtmax = T / 50, maxiters = 10^8, callback = cb)
    w = [u[1] for u in r.sol.u]   # raw solver state, before the clamp in simulate_memristor
    @printf("threshold  %-8s raw min %.4f  raw max %.4f  last-cycle swing %.6f\n",
            r.sol.retcode, ext[1], ext[2], swing(w))
    writecsv("threshold_last_cycle.csv", ("t_s", "V", "w", "I_A"),
             (r.t .- (NCYC - 1) * T), r.V, w, r.I)
end

# 0.4 swing against frequency, with the closed form (window :none):
#   dx = k_off/(L 2 pi f) * (2 cos(th0)/v_off - pi + 2 th0),  th0 = asin(v_off)
let p = VTEAMParams(), L = p.w_off - p.w_on, th0 = asin(p.v_off)
    exact(f) = p.k_off / (L * 2π * f) * (2cos(th0) / p.v_off - π + 2th0)
    fs = 10 .^ range(log10(3e6), log10(1e11), length = 25)
    sim = map(fs) do f
        r = simulate_vteam(p, (0.0, 3 / f), t -> sin(2π * f * t);
                           saveat = range(2 / f, 3 / f, length = 2001))
        state_swing(r)
    end
    writecsv("swing_vs_frequency.csv", ("f_Hz", "swing_sim", "swing_exact"), fs, sim, min.(exact.(fs), 1.0))
end

# 0.4 the solver-skip bug: a 1 V, 1 ns write pulse at t = 50 ns in a 100 ns run.
# Below threshold dx/dt = 0, so without a step limit the solver steps over the pulse.
let p = VTEAMParams()
    pulse(t) = 50e-9 <= t < 51e-9 ? 1.0 : 0.0
    ts = range(0, 100e-9, length = 4001)
    r_skip = simulate_vteam(p, (0.0, 100e-9), pulse; saveat = ts, dtmax = Inf)
    r_ok = simulate_vteam(p, (0.0, 100e-9), pulse; saveat = ts)
    @printf("skip demo: write swing  dtmax=Inf %.5f   default %.5f\n", state_swing(r_skip), state_swing(r_ok))
    writecsv("skip_pulse.csv", ("t_s", "V", "x_no_dtmax", "x_default"), collect(ts), pulse.(ts), r_skip.x, r_ok.x)
end

# ---------------------------------------------------------------- Part 2: plot from CSV

using Plots
gr()
default(fontfamily = "sans-serif", linewidth = 1.6, framestyle = :box, grid = true, gridalpha = 0.15,
        legendfontsize = 8, guidefontsize = 9, tickfontsize = 8, titlefontsize = 10, dpi = 200)
const COL = Dict(:none => "#1f4e79", :biolek => "#2e8b57", :kvatinsky => "#c76b00", :joglekar => "#b22222")

# Figure 1: the last of NCYC cycles, every window
pa = plot(xlabel = "time in cycle $(NCYC) (µs)", ylabel = "state x", ylims = (-0.05, 1.05),
          title = "State over the last cycle", legend = false, right_margin = 14Plots.mm)
pb = plot(xlabel = "V (V)", ylabel = "I (mA)", title = "I–V, last cycle", legend = :topleft,
          left_margin = 8Plots.mm)
for w in WINDOWS
    d = readcsv("window_$(w)_last_cycle.csv")
    plot!(pa, d[:, 1] .* 1e6, d[:, 3]; label = string(w), color = COL[w])
    plot!(pb, d[:, 2], d[:, 4] .* 1e3; label = string(w), color = COL[w])
end
d = readcsv("window_none_last_cycle.csv")
plot!(twinx(pa), d[:, 1] .* 1e6, d[:, 2]; color = :gray, linestyle = :dash, label = "", ylabel = "V (V)",
      ylims = (-1.05, 1.05))
fig1 = plot(pa, pb; layout = (1, 2), size = (1100, 420), left_margin = 4Plots.mm, bottom_margin = 5Plots.mm,
            plot_title = "VTEAM window test: 1 V, 1 MHz sine, $(NCYC) cycles", plot_titlefontsize = 11)
savefig(fig1, joinpath(OUT, "window_test.png"))

# Figure 2: Threshold model, last cycle
d = readcsv("threshold_last_cycle.csv")
pc = plot(d[:, 1] .* 1e3, d[:, 3]; xlabel = "time in cycle $(NCYC) (ms)", ylabel = "raw state w",
          ylims = (-0.05, 1.05), label = "w (raw, unclamped)", color = COL[:biolek], title = "State")
hline!(pc, [0, 1]; color = :black, linestyle = :dot, label = "bounds")
pd = plot(d[:, 2], d[:, 4] .* 1e3; xlabel = "V (V)", ylabel = "I (mA)", label = "", color = COL[:biolek],
          title = "I–V")
fig2 = plot(pc, pd; layout = (1, 2), size = (1000, 400), left_margin = 4Plots.mm, bottom_margin = 5Plots.mm,
            plot_title = "Threshold model (Biolek window): 1 V, 1 kHz sine, cycle $(NCYC)",
            plot_titlefontsize = 11)
savefig(fig2, joinpath(OUT, "threshold_window_test.png"))

# Figure 3: swing vs frequency, and the skipped half-cycles
d = readcsv("swing_vs_frequency.csv")
pe = plot(d[:, 1], d[:, 3]; xscale = :log10, yscale = :log10, label = "closed form (∝ 1/f)", color = :black,
          xlabel = "drive frequency (Hz)", ylabel = "steady-state swing of x", title = "Too fast: swing falls as 1/f",
          legend = :bottomleft)
scatter!(pe, d[:, 1], max.(d[:, 2], 1e-12); label = "simulated", color = COL[:none], markersize = 3.5)
hline!(pe, [1e-3]; color = COL[:joglekar], linestyle = :dash, label = "assert_state_moved threshold")
d = readcsv("skip_pulse.csv")
pf = plot(d[:, 1] .* 1e9, d[:, 4]; label = "default dtmax (run/1000)", color = COL[:none], xlabel = "t (ns)",
          ylabel = "state x", title = "1 ns write pulse: no step limit, no write", legend = :left,
          right_margin = 14Plots.mm)
plot!(pf, d[:, 1] .* 1e9, d[:, 3]; label = "dtmax = Inf", color = COL[:joglekar], linestyle = :dash)
plot!(twinx(pf), d[:, 1] .* 1e9, d[:, 2]; color = :gray, alpha = 0.6, label = "", ylabel = "V (V)",
      ylims = (-0.05, 1.6))
fig3 = plot(pe, pf; layout = (1, 2), size = (1100, 420), left_margin = 4Plots.mm, bottom_margin = 5Plots.mm)
savefig(fig3, joinpath(OUT, "noop_writes.png"))

println("wrote ", OUT)
