# Stage 1, step 4: read disturb against the switching threshold.
#
#   julia --project=scripts scripts/stage1_read_disturb.jl      (from memristor-sota/)
#
# A read must not move the state. VTEAM only moves when the voltage across the RRAM
# passes a threshold (v_off for positive reads, v_on for negative ones), so the margin
# between V_read and the threshold decides everything. Two parts:
#
#   A. One device held at ±V_read, thresholds swept around V_read: how many reads until
#      the state drifts by half a conductance level (the read is then wrong by one level)?
#   B. A 128 x 128 tile, all inputs at V_read (worst case): the voltage that actually
#      reaches each RRAM after wire IR drop and the access transistor, and the fraction
#      of cells above threshold, passive vs 1T1R.
#
# VTEAM rates (k_on, k_off, alpha) are the demo values of VTEAMParams, not a device fit,
# so the read COUNTS scale with them (count ∝ 1/k); where the threshold boundary lies
# does not depend on them. Part 1 writes results/stage1/; part 2 plots from those files.

using MemristorODE
using DelimitedFiles, Printf, Random, Statistics, TOML

const P = TOML.parsefile(joinpath(@__DIR__, "..", "params", "tile_1t1r.toml"))
const OUT = joinpath(@__DIR__, "..", "results", "stage1")
mkpath(OUT)
rr, ac, wi, rd = P["rram"], P["access"], P["wires"], P["read"]
const V_READ, T_READ = rd["V_read"], rd["t_read"]
const DX_FAIL = 1 / (2 * (rr["levels"] - 1))        # half a level, in normalized state
const N_MAX = 1e12                                  # reads simulated (1e4 s at 10 ns)

# ---------------------------------------------------------------- Part A: one device
ratios = [0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0, 1.01, 1.05, 1.25, 1.5, 2.5]   # |threshold| / V_read
open(joinpath(OUT, "disturb_single.csv"), "w") do io
    println(io, "polarity,threshold_V,ratio,reads_to_fail_sim,reads_to_fail_analytic,dx_after_1e6_reads")
    for pol in (+1, -1), ρ in ratios
        th = ρ * V_READ
        p = pol > 0 ? VTEAMParams(v_off = th) : VTEAMParams(v_on = -th)
        V = pol * V_READ
        # analytic: window :none, constant voltage -> constant rate until the bound
        rate = abs(vteam_dwdt(V, p.w_init, p)) / (p.w_off - p.w_on)       # 1/s, normalized
        n_an = rate > 0 ? DX_FAIL / (rate * T_READ) : Inf
        tend = N_MAX * T_READ
        ts = vcat(0.0, 10 .^ range(log10(T_READ), log10(tend), length = 400))
        r = simulate_vteam(p, (0.0, tend), t -> V; saveat = ts, tstops = ts)
        dx = abs.(r.x .- r.x[1])
        k = findfirst(>=(DX_FAIL), dx)
        n_sim = k === nothing ? Inf : r.t[k] / T_READ
        k6 = findfirst(>=(1e6 * T_READ), r.t)
        @printf("%s read, |threshold| = %.3f V (%.2f V_read): reads to fail sim %.3g, analytic %.3g\n",
                pol > 0 ? "+" : "-", th, ρ, n_sim, n_an)
        println(io, join((pol, th, ρ, n_sim, n_an, dx[k6]), ","))
        if pol > 0 && ρ in (0.5, 0.9, 0.99, 1.0, 1.05)
            writedlm(joinpath(OUT, "disturb_trace_ratio$(ρ).csv"), hcat(r.t ./ T_READ, r.x), ',')
        end
    end
end

# ---------------------------------------------------------------- Part B: the array
N = 128
rng = MersenneTwister(7)
G = rr["G_min"] .+ (rr["G_max"] - rr["G_min"]) .* rand(rng, N, N)
Vin = fill(V_READ, N)
tiles = [("passive", TileParams(r_row = wi["r_row"], r_col = wi["r_col"])),
         ("1t1r", TileParams(r_row = wi["r_row"], r_col = wi["r_col"], R_access = ac["R_access"]))]
vth = range(0.05, 0.25, length = 81)
frac = zeros(length(vth), length(tiles))
for (k, (name, tp)) in enumerate(tiles)
    Vc = crossbar_solve(CrossbarSolver(G, tp), Vin).V_cell
    writedlm(joinpath(OUT, "disturb_vcell_$(name).csv"), Vc, ',')
    frac[:, k] = [mean(Vc .> v) for v in vth]
    @printf("%-8s V_cell: min %.4f V, max %.4f V, mean %.4f V  (V_read = %.2f V)\n",
            name, minimum(Vc), maximum(Vc), mean(Vc), V_READ)
end
open(joinpath(OUT, "disturb_array_fraction.csv"), "w") do io
    println(io, "v_off_V,frac_passive,frac_1t1r")
    writedlm(io, hcat(vth, frac), ',')
end

# ---------------------------------------------------------------- Part 2: plot from CSV
using Plots
gr()
default(fontfamily = "sans-serif", linewidth = 1.6, framestyle = :box, grid = true, gridalpha = 0.15,
        legendfontsize = 8, guidefontsize = 9, tickfontsize = 8, titlefontsize = 10, dpi = 200)
csv(name) = readdlm(joinpath(OUT, name), ',', Float64; header = true)[1]

pa = plot(xscale = :log10, xlabel = "number of reads", ylabel = "state x", legend = :left,
          title = "Positive reads at $(V_READ) V, x starts at 0.5", xlims = (1, N_MAX))
for (ρ, c) in zip((0.5, 0.9, 0.99, 1.0, 1.05), ("#b22222", "#c76b00", "#2e8b57", "#1f4e79", "#555555"))
    t = readdlm(joinpath(OUT, "disturb_trace_ratio$(ρ).csv"), ',')
    keep = t[:, 1] .>= 1
    plot!(pa, t[keep, 1], t[keep, 2]; label = @sprintf("v_off = %.2f V_read", ρ), color = c)
end
hline!(pa, [0.5 + DX_FAIL]; color = :gray, linestyle = :dash, label = "half a level ($(rr["levels"]) levels)")

d = csv("disturb_single.csv")
pb = plot(xlabel = "|threshold| / V_read", ylabel = "reads until off by half a level", yscale = :log10,
          title = "Read disturb vs threshold", legend = :topleft, xlims = (0.2, 1.1))
for (pol, c, lbl) in ((1, "#1f4e79", "+V_read vs v_off"), (-1, "#c76b00", "−V_read vs v_on"))
    k = (d[:, 1] .== pol) .& isfinite.(d[:, 4])
    plot!(pb, d[k, 3], d[k, 4]; marker = :circle, color = c, label = lbl)
    plot!(pb, d[k, 3], d[k, 5]; color = c, linestyle = :dot, label = "")
end
vline!(pb, [1.0]; color = :black, linestyle = :dash, label = "threshold = V_read (no disturb at or above)")

vp, v1 = readdlm(joinpath(OUT, "disturb_vcell_passive.csv"), ','), readdlm(joinpath(OUT, "disturb_vcell_1t1r.csv"), ',')
lims = (min(minimum(vp), minimum(v1)), V_READ)
pc = heatmap(vp; yflip = true, clims = lims, color = :viridis, xlabel = "column", ylabel = "row",
             title = "Voltage across RRAM, passive (V)", colorbar_title = "")
pd = heatmap(v1; yflip = true, clims = lims, color = :viridis, xlabel = "column", ylabel = "row",
             title = "Voltage across RRAM, 1T1R (V)")
f = csv("disturb_array_fraction.csv")
pe = plot(f[:, 1], 100 .* f[:, 2]; label = "passive", color = "#1f4e79", xlabel = "v_off (V)",
          ylabel = "cells above threshold (%)", title = "All inputs at V_read = $(V_READ) V, $(N)×$(N)")
plot!(pe, f[:, 1], 100 .* f[:, 3]; label = "1T1R, R_access = $(round(Int, ac["R_access"])) Ω", color = "#2e8b57")
vline!(pe, [V_READ]; color = :black, linestyle = :dash, label = "V_read")

fig1 = plot(pa, pb; layout = (1, 2), size = (1150, 430), left_margin = 5Plots.mm, bottom_margin = 5Plots.mm,
            plot_title = "Read disturb, one VTEAM device (demo rates: counts scale as 1/k)", plot_titlefontsize = 10)
savefig(fig1, joinpath(OUT, "read_disturb_single.png"))
fig2 = plot(pc, pd, pe; layout = (1, 3), size = (1500, 430), left_margin = 5Plots.mm, bottom_margin = 6Plots.mm,
            plot_title = "Read disturb across a tile — PLACEHOLDER device parameters", plot_titlefontsize = 10)
savefig(fig2, joinpath(OUT, "read_disturb_array.png"))
println("wrote ", OUT)
