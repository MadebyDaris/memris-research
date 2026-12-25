# Stage 1, steps 2-3: calibrate the MemristorODE tile solver against Xyce.
#
#   julia --project=scripts scripts/stage1_xyce_compare.jl          (from memristor-sota/)
#   NMAX=32 julia --project=scripts scripts/stage1_xyce_compare.jl  (quick run)
#
# Same random tiles (G uniform in [G_min, G_max], inputs uniform in [0, V_read]) through
# Xyce and through CrossbarSolver. Four configurations:
#   passive   : wires, no access transistor
#   1t1r      : wires + access resistor
#   1t1r_sinh : wires + access resistor + sinh RRAM
#   mosfet    : Xyce with a real level-1 NMOS per cell, Julia with the equivalent resistor
#               (not the same circuit: measures the error of "transistor on = resistor")
# Part 1 writes results/stage1/; part 2 plots from those files only.

using MemristorODE, XyceSim
using DelimitedFiles, Printf, Random, Statistics, TOML

const P = TOML.parsefile(joinpath(@__DIR__, "..", "params", "tile_1t1r.toml"))
const OUT = joinpath(@__DIR__, "..", "results", "stage1")
const RUNS = joinpath(OUT, "xyce_runs")
mkpath(RUNS)
const NS = filter(<=(parse(Int, get(ENV, "NMAX", "128"))), [8, 16, 32, 64, 128])
const SEEDS = 1:2

rr, ac, wi, rd = P["rram"], P["access"], P["wires"], P["read"]
R_mos = mosfet_on_resistance(KP = ac["KP"], W = ac["W"], L = ac["L"], VTO = ac["VTO"], VGS = ac["VG"])
wires = (r_row = wi["r_row"], r_col = wi["r_col"])
configs = [
    ("passive",   (; wires..., R_access = 0.0),                          (; wires..., R_access = 0.0)),
    ("1t1r",      (; wires..., R_access = ac["R_access"]),               (; wires..., R_access = ac["R_access"])),
    ("1t1r_sinh", (; wires..., R_access = ac["R_access"], V0 = rr["V0"]), (; wires..., R_access = ac["R_access"], V0 = rr["V0"])),
    ("mosfet",    (; wires..., access = :mosfet, VG = ac["VG"], KP = ac["KP"], W = ac["W"], L = ac["L"], VTO = ac["VTO"]),
                  (; wires..., R_access = R_mos)),
]

# ---------------------------------------------------------------- Part 1: simulate
summary = open(joinpath(OUT, "xyce_compare.csv"), "w")
println(summary, "N,config,seed,max_rel_err,median_rel_err,t_xyce_s,t_julia_build_s,t_julia_solve_s")
simulate_tile(rand(2, 2) .* 1e-5, [0.1, 0.1])            # warm up Jyce / Xyce
crossbar_solve(CrossbarSolver(rand(2, 2) .* 1e-5, TileParams()), [0.1, 0.1])
for N in NS, seed in SEEDS
    rng = MersenneTwister(1000N + seed)
    G = rr["G_min"] .+ (rr["G_max"] - rr["G_min"]) .* rand(rng, N, N)
    V = rd["V_read"] .* rand(rng, N)
    writedlm(joinpath(RUNS, "G_N$(N)_s$(seed).csv"), G, ',')
    writedlm(joinpath(RUNS, "V_N$(N)_s$(seed).csv"), V, ',')
    for (name, xkw, jkw) in configs
        tx = @elapsed Ix = simulate_tile(G, V; xkw...)
        tb = @elapsed s = CrossbarSolver(G, TileParams(; jkw...))
        crossbar_solve(s, V)
        ts = minimum(@elapsed(crossbar_solve(s, V)) for _ in 1:5)
        Ij = crossbar_solve(s, V).I
        rel = abs.(Ij .- Ix) ./ abs.(Ix)
        @printf("N=%4d seed=%d %-10s max rel err %.2e   Xyce %7.2f s   Julia build %.4f s, solve %.5f s\n",
                N, seed, name, maximum(rel), tx, tb, ts)
        flush(stdout)
        println(summary, join((N, name, seed, maximum(rel), median(rel), tx, tb, ts), ","))
        open(joinpath(RUNS, "I_N$(N)_s$(seed)_$(name).csv"), "w") do io
            println(io, "column,I_xyce_A,I_julia_A")
            writedlm(io, hcat(1:N, Ix, Ij), ',')
        end
    end
end
close(summary)

# ---------------------------------------------------------------- Part 2: plot from CSV
using Plots
gr()
default(fontfamily = "sans-serif", linewidth = 1.6, framestyle = :box, grid = true, gridalpha = 0.15,
        legendfontsize = 8, guidefontsize = 9, tickfontsize = 8, titlefontsize = 10, dpi = 200)
d, h = readdlm(joinpath(OUT, "xyce_compare.csv"), ',', Any; header = true)
col(name) = d[:, findfirst(==(name), vec(h))]
Nc, cfg = Int.(col("N")), String.(col("config"))
err, tx, tj = Float64.(col("max_rel_err")), Float64.(col("t_xyce_s")), Float64.(col("t_julia_solve_s"))
COLS = Dict("passive" => "#1f4e79", "1t1r" => "#2e8b57", "1t1r_sinh" => "#c76b00", "mosfet" => "#b22222")
LBL = Dict("passive" => "passive", "1t1r" => "1T1R (resistor)", "1t1r_sinh" => "1T1R + sinh I–V",
           "mosfet" => "NMOS in Xyce vs resistor in Julia")

pa = plot(xscale = :log2, yscale = :log10, xlabel = "tile size N (N × N)", ylabel = "max relative error",
          title = "Julia tile solver vs Xyce, column currents", legend = :right, xticks = (NS, string.(NS)))
for c in ["passive", "1t1r", "1t1r_sinh", "mosfet"]
    k = cfg .== c
    Nu = sort(unique(Nc[k]))
    plot!(pa, Nu, [maximum(err[k .& (Nc .== n)]) for n in Nu]; marker = :circle, label = LBL[c], color = COLS[c])
end
hline!(pa, [1e-2]; color = :gray, linestyle = :dash, label = "1 % target")
pb = plot(xscale = :log2, yscale = :log10, xlabel = "tile size N (N × N)", ylabel = "time per read (s)",
          title = "Speed (1T1R, linear)", legend = :topleft, xticks = (NS, string.(NS)))
k = cfg .== "1t1r"
Nu = sort(unique(Nc[k]))
plot!(pb, Nu, [median(tx[k .& (Nc .== n)]) for n in Nu]; marker = :circle, label = "Xyce (whole run)", color = "#b22222")
plot!(pb, Nu, [median(tj[k .& (Nc .== n)]) for n in Nu]; marker = :circle, label = "Julia (solve, factorized)", color = "#1f4e79")
fig = plot(pa, pb; layout = (1, 2), size = (1150, 430), left_margin = 5Plots.mm, bottom_margin = 5Plots.mm,
           plot_title = "Stage 1 calibration — PLACEHOLDER device parameters", plot_titlefontsize = 10)
savefig(fig, joinpath(OUT, "xyce_compare.png"))
println("wrote ", OUT)
