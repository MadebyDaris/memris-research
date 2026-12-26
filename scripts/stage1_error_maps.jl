# Stage 1, step 5: MVM error maps of a 1T1R tile.
#
#   julia --project=scripts scripts/stage1_error_maps.jl         (from memristor-sota/)
#   QUICK=1 julia --project=scripts scripts/stage1_error_maps.jl (smaller grids)
#
# Every number comes from params/tile_1t1r.toml; change that file and rerun.
# Workload: G uniform in [G_min, G_max], inputs uniform in [0, V_read], 3 seeds.
# Error metric: relative error of each column current, |I - I_ref| / I_ref, averaged
# over columns and seeds ("mean") and its 95th percentile ("p95"). The error DEPENDS on
# this workload (dense uniform weights and inputs is close to the worst case for IR drop).
#
# Effects, each against the reference that isolates it:
#   IR drop         : wires r_w vs ideal wires, same cells (access transistor included)
#   access (1T)     : G / (1 + G R_access) vs G, ideal wires (a known, calibratable distortion)
#   nonlinearity    : sinh cells vs linear cells, with wires
#   programming     : quantized + programming error vs target G
#   read noise      : one noisy read vs the noise-free read
#   total           : everything vs the ideal product G_target' V
#
# Part 1 writes results/stage1/errmap_*.csv; part 2 plots from those files only.
# Spot checks: a few IR-drop points are recomputed in Xyce through Jyce.

using MemristorODE, XyceSim
using DelimitedFiles, LinearAlgebra, Printf, Random, Statistics, TOML

const P = TOML.parsefile(joinpath(@__DIR__, "..", "params", "tile_1t1r.toml"))
const OUT = joinpath(@__DIR__, "..", "results", "stage1")
mkpath(OUT)
rr, ac, wi, rd = P["rram"], P["access"], P["wires"], P["read"]
const QUICK = get(ENV, "QUICK", "0") == "1"
const SEEDS = 1:3
const RA, VREAD, RW0 = ac["R_access"], rd["V_read"], wi["r_row"]
const GMIN0, GMAX0 = rr["G_min"], rr["G_max"]

relerr(I, Iref) = abs.(I .- Iref) ./ abs.(Iref)
function workload(N, Gmin, Gmax, seed)
    rng = MersenneTwister(10_000N + seed)
    return Gmin .+ (Gmax - Gmin) .* rand(rng, N, N), VREAD .* rand(rng, N), rng
end
ir_error(G, V, rw) = relerr(crossbar_solve(CrossbarSolver(G, TileParams(r_row = rw, r_col = rw, R_access = RA)), V).I,
                            crossbar_solve(CrossbarSolver(G, TileParams(r_row = 0, r_col = 0, R_access = RA)), V).I)
summ(e) = (mean(e), quantile(e, 0.95))
writecsv(name, header, rows) = open(joinpath(OUT, name), "w") do io
    println(io, join(header, ","))
    for r in rows
        println(io, join(r, ","))
    end
end

# ---------------------------------------------------------------- Part 1: compute
NS = QUICK ? [16, 32, 64, 128] : [16, 32, 64, 128, 256, 512]
RWS = [0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
GMAXS = [10e-6, 25e-6, 50e-6, 100e-6, 200e-6]
ONOFFS = [5, 10, 20, 50, 100, 1000]

# Map 1: IR drop vs N and wire resistance (G range from params)
rows = Any[]
for N in NS, rw in RWS
    e = reduce(vcat, (ir_error(workload(N, GMIN0, GMAX0, s)[1:2]..., rw) for s in SEEDS))
    m, p = summ(e)
    push!(rows, (N, rw, GMAX0, GMAX0 / GMIN0, m, p))
    @printf("IR  N=%4d r_w=%5.2f Ω            mean %.3e  p95 %.3e\n", N, rw, m, p)
end
# Map 2: IR drop vs N and G_max (on/off from params, wire from params)
for N in NS, gmax in GMAXS
    e = reduce(vcat, (ir_error(workload(N, gmax * GMIN0 / GMAX0, gmax, s)[1:2]..., RW0) for s in SEEDS))
    m, p = summ(e)
    push!(rows, (N, RW0, gmax, GMAX0 / GMIN0, m, p))
    @printf("IR  N=%4d G_max=%5.1f µS         mean %.3e  p95 %.3e\n", N, gmax * 1e6, m, p)
end
# Map 3: IR drop vs N and on/off ratio (G_max and wire from params)
for N in NS, oo in ONOFFS
    e = reduce(vcat, (ir_error(workload(N, GMAX0 / oo, GMAX0, s)[1:2]..., RW0) for s in SEEDS))
    m, p = summ(e)
    push!(rows, (N, RW0, GMAX0, oo, m, p))
    @printf("IR  N=%4d on/off=%5d            mean %.3e  p95 %.3e\n", N, oo, m, p)
end
writecsv("errmap_ir.csv", ("N", "r_w", "G_max", "on_off", "mean_err", "p95_err"), unique(rows))

# Breakdown by effect at the params point, against N
NB = QUICK ? [16, 32, 64] : [16, 32, 64, 128, 256]
noise = NoiseParams(sigma_read = rr["sigma_read"], sigma_out = rd["sigma_out"], bandwidth = rd["bandwidth"])
rows = Any[]
for N in NB
    acc = Dict(k => Float64[] for k in ("ir", "access", "nonlinear", "programming", "read_noise", "total"))
    for s in SEEDS
        Gt, V, rng = workload(N, GMIN0, GMAX0, s)
        ideal = Gt' * V
        lin_w = crossbar_solve(CrossbarSolver(Gt, TileParams(r_row = RW0, r_col = RW0, R_access = RA)), V).I
        lin_0 = crossbar_solve(CrossbarSolver(Gt, TileParams(r_row = 0, r_col = 0, R_access = RA)), V).I
        append!(acc["ir"], relerr(lin_w, lin_0))
        append!(acc["access"], relerr(lin_0, ideal))
        nl_w = crossbar_solve(CrossbarSolver(Gt, TileParams(r_row = RW0, r_col = RW0, R_access = RA, V0 = rr["V0"])), V).I
        append!(acc["nonlinear"], relerr(nl_w, lin_w))
        Gp = program_conductances(Gt; G_min = GMIN0, G_max = GMAX0, levels = rr["levels"],
                                  sigma_prog = rr["sigma_prog"], rng)
        append!(acc["programming"], relerr(Gp' * V, ideal))
        s_full = CrossbarSolver(Gp, TileParams(r_row = RW0, r_col = RW0, R_access = RA, V0 = rr["V0"]))
        clean = crossbar_solve(s_full, V).I
        noisy = crossbar_read(s_full, V; noise, rng)
        append!(acc["read_noise"], relerr(noisy, clean))
        append!(acc["total"], relerr(noisy, ideal))
    end
    for k in ("ir", "access", "nonlinear", "programming", "read_noise", "total")
        m, p = summ(acc[k])
        push!(rows, (N, k, m, p))
    end
    @printf("breakdown N=%4d  IR %.2e  access %.2e  nonlin %.2e  prog %.2e  read %.2e  TOTAL %.2e\n", N,
            mean(acc["ir"]), mean(acc["access"]), mean(acc["nonlinear"]), mean(acc["programming"]),
            mean(acc["read_noise"]), mean(acc["total"]))
end
writecsv("errmap_breakdown.csv", ("N", "effect", "mean_err", "p95_err"), rows)

# Spot checks in Xyce (through Jyce): IR-drop error computed by both
rows = Any[]
for (N, rw) in ((16, 0.1), (16, 5.0), (64, 0.1), (64, 5.0))
    G, V, _ = workload(N, GMIN0, GMAX0, 1)
    Ix_w = simulate_tile(G, V; r_row = rw, r_col = rw, R_access = RA)
    Ix_0 = simulate_tile(G, V; r_row = 0, r_col = 0, R_access = RA)
    ej, ex = mean(ir_error(G, V, rw)), mean(relerr(Ix_w, Ix_0))
    @printf("Xyce check N=%3d r_w=%.1f: IR error Julia %.6e  Xyce %.6e\n", N, rw, ej, ex)
    push!(rows, (N, rw, ej, ex))
end
writecsv("errmap_xyce_check.csv", ("N", "r_w", "mean_err_julia", "mean_err_xyce"), rows)

# ---------------------------------------------------------------- Part 2: plot from CSV
using Plots
gr()
default(fontfamily = "sans-serif", linewidth = 1.6, framestyle = :box, grid = true, gridalpha = 0.15,
        legendfontsize = 7, guidefontsize = 9, tickfontsize = 8, titlefontsize = 10, dpi = 200)
d, h = readdlm(joinpath(OUT, "errmap_ir.csv"), ',', Float64; header = true)
cN, crw, cg, coo, cm = (d[:, k] for k in 1:5)
Ns = sort(unique(cN))
isdef(x, v) = isapprox(x, v; rtol = 1e-9)

function heat(xvals, xlabel, select, xfmt)
    Z = [mean(cm[select.(eachindex(cN), Ref(n), Ref(x))]) for n in Ns, x in xvals]
    heatmap(1:length(xvals), 1:length(Ns), log10.(100 .* Z); color = :viridis,
            xticks = (1:length(xvals), xfmt.(xvals)), yticks = (1:length(Ns), string.(Int.(Ns))),
            xlabel = xlabel, ylabel = "tile size N", colorbar_title = "log10 mean error (%)", clims = (-2, 2))
    for i in eachindex(Ns), j in eachindex(xvals)
        annotate!(j, i, text(@sprintf("%.2g", 100 * Z[i, j]), 6, :white))
    end
    Plots.current()
end
sel_rw(i, n, x) = cN[i] == n && isdef(crw[i], x) && isdef(cg[i], GMAX0) && isdef(coo[i], GMAX0 / GMIN0)
sel_g(i, n, x) = cN[i] == n && isdef(cg[i], x) && isdef(crw[i], RW0) && isdef(coo[i], GMAX0 / GMIN0)
sel_oo(i, n, x) = cN[i] == n && isdef(coo[i], x) && isdef(crw[i], RW0) && isdef(cg[i], GMAX0)
p1 = heat(RWS, "wire resistance per cell (Ω)", sel_rw, x -> string(x)); title!(p1, "IR-drop error (%) vs N, r_w")
p2 = heat(GMAXS, "G_max (µS)", sel_g, x -> string(round(Int, 1e6x))); title!(p2, "IR-drop error (%) vs N, G_max")
p3 = heat(ONOFFS, "on/off ratio", sel_oo, x -> string(x)); title!(p3, "IR-drop error (%) vs N, on/off")

# Error law: collapse every IR point onto x = N^2 r_w G_eff, G_eff = mean cell branch conductance
geff(gmax, oo) = (gm = (gmax + gmax / oo) / 2; gm / (1 + gm * RA))
x = cN .^ 2 .* crw .* geff.(cg, coo)
# fit the small-error regime only: above ~10 % the error saturates (it cannot pass 100 %)
k = 0 .< cm .< 0.10
A = hcat(ones(sum(k)), log10.(x[k]))
c = A \ log10.(cm[k])
p4 = scatter(x[cm .> 0], 100 .* cm[cm .> 0]; xscale = :log10, yscale = :log10, markersize = 3, color = "#1f4e79",
             label = "IR-drop runs", xlabel = "N² · r_w · G_eff", ylabel = "mean error (%)",
             title = @sprintf("Error law (fit below 10 %%): err ≈ %.3g · (N² r_w G_eff)^%.2f", 10^c[1], c[2]), legend = :topleft)
xs = 10 .^ range(log10(minimum(x[k])), log10(maximum(x[k])), length = 50)   # fit range only
plot!(p4, xs, 100 .* 10 .^ (c[1] .+ c[2] .* log10.(xs)); color = :black, label = "power-law fit")
hline!(p4, [1, 2, 5]; color = :gray, linestyle = :dash, label = "1, 2, 5 %")
open(joinpath(OUT, "errmap_law.csv"), "w") do io
    println(io, "prefactor,exponent")
    println(io, 10^c[1], ",", c[2])
end

b, hb = readdlm(joinpath(OUT, "errmap_breakdown.csv"), ',', Any; header = true)
p5 = plot(xscale = :log2, yscale = :log10, xlabel = "tile size N", ylabel = "mean error (%)",
          title = "Error by effect (params point)", legend = :outerright,
          xticks = (NB, string.(NB)))
for (eff, col, lbl) in (("ir", "#1f4e79", "IR drop"), ("access", "#888888", "access transistor"),
                        ("nonlinear", "#c76b00", "sinh nonlinearity"), ("programming", "#2e8b57", "quantization + prog. error"),
                        ("read_noise", "#9467bd", "read noise"), ("total", "#b22222", "total vs G'V"))
    kk = String.(b[:, 2]) .== eff
    plot!(p5, Int.(b[kk, 1]), 100 .* Float64.(b[kk, 3]); marker = :circle, color = col, label = lbl,
          linewidth = eff == "total" ? 2.6 : 1.6)
end
hline!(p5, [1, 2, 5]; color = :gray, linestyle = :dash, label = "")

fig = plot(p1, p2, p3, p4, p5, plot(framestyle = :none, grid = false);
           layout = (2, 3), size = (1700, 950), left_margin = 6Plots.mm, bottom_margin = 6Plots.mm,
           plot_title = "Stage 1 error maps, 1T1R tile — PLACEHOLDER device parameters", plot_titlefontsize = 11)
savefig(fig, joinpath(OUT, "error_maps.png"))

# Largest N under 1 / 2 / 5 % (IR drop only, params G range), per wire resistance
open(joinpath(OUT, "errmap_max_N.csv"), "w") do io
    println(io, "r_w,max_N_1pct,max_N_2pct,max_N_5pct")
    for rw in RWS
        e = [mean(cm[sel_rw.(eachindex(cN), Ref(n), Ref(rw))]) for n in Ns]
        lim(t) = (ok = Ns[e .<= t]; isempty(ok) ? 0 : Int(maximum(ok)))
        println(io, join((rw, lim(0.01), lim(0.02), lim(0.05)), ","))
        @printf("r_w = %4.2f Ω: largest N (IR only) under 1%%: %d, 2%%: %d, 5%%: %d\n", rw, lim(0.01), lim(0.02), lim(0.05))
    end
end
println("wrote ", OUT)
