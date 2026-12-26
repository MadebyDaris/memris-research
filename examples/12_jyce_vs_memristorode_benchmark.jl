# 12 - Cross-validation & benchmark: Jyce (Xyce C++) vs MemristorODE (pure Julia).
#
# Run: julia --project=scripts examples/12_jyce_vs_memristorode_benchmark.jl
#
# Bridges the two engines in this repo across sizes N = 4, 8, 16, 32, 64:
#   - 1T1R linear tile (exact circuit match: error should be near machine precision!)
#   - 1T1R nonlinear sinh RRAM (Xyce Behavioral vs MemristorODE Newton solver)
#   - Real level-1 NMOS in Xyce vs equivalent R_on resistor in MemristorODE
#   - Runtime comparison: Xyce full run vs MemristorODE build + factorized solve

include(joinpath(@__DIR__, "common.jl"))
using MemristorODE
using XyceSim: simulate_tile, mosfet_on_resistance
setup_plots!()
require_native!()

println("12: Jyce (Xyce) vs MemristorODE cross-validation & benchmark...")

sizes = [4, 8, 16, 32, 64]
G_MIN, G_MAX, V_READ = 1e-6, 100e-6, 0.2
R_ACC, RW, V0 = 2000.0, 1.0, 0.25
KP, W_M, L_M, VTO, VG = 200e-6, 1e-6, 0.32e-6, 0.4, 1.2
R_MOS = mosfet_on_resistance(KP = KP, W = W_M, L = L_M, VTO = VTO, VGS = VG)

# Warm up both engines (with matching 1T1R parameters)
simulate_tile(rand(4, 4) .* 1e-5, fill(0.1, 4); r_row = RW, r_col = RW, R_access = R_ACC)
crossbar_solve(CrossbarSolver(rand(4, 4) .* 1e-5, TileParams(r_row = RW, r_col = RW, R_access = R_ACC)), fill(0.1, 4))

err_lin, err_sinh, err_mos = Float64[], Float64[], Float64[]
t_xyce, t_jbuild, t_jsolve = Float64[], Float64[], Float64[]
Ix_parity, Ij_parity = Float64[], Float64[]
mos_col_errs = Float64[]

for N in sizes
    rng = MersenneTwister(500 + N)
    G = G_MIN .+ (G_MAX - G_MIN) .* rand(rng, N, N)
    V = V_READ .* rand(rng, N)

    # 1) Linear 1T1R
    tx = @elapsed Ix = simulate_tile(G, V; r_row = RW, r_col = RW, R_access = R_ACC)
    tb = @elapsed s = CrossbarSolver(G, TileParams(r_row = RW, r_col = RW, R_access = R_ACC))
    crossbar_solve(s, V)
    ts = minimum(@elapsed(crossbar_solve(s, V)) for _ in 1:5)
    Ij = crossbar_solve(s, V).I
    push!(err_lin, maximum(abs.(Ij .- Ix) ./ abs.(Ix)))
    push!(t_xyce, tx)
    push!(t_jbuild, tb)
    push!(t_jsolve, ts)
    if N == 32
        append!(Ix_parity, Ix .* 1e3)
        append!(Ij_parity, Ij .* 1e3)
    end

    # 2) Nonlinear sinh RRAM
    Ix_s = simulate_tile(G, V; r_row = RW, r_col = RW, R_access = R_ACC, V0 = V0)
    Ij_s = crossbar_solve(CrossbarSolver(G, TileParams(r_row = RW, r_col = RW, R_access = R_ACC, V0 = V0)), V).I
    push!(err_sinh, maximum(abs.(Ij_s .- Ix_s) ./ abs.(Ix_s)))

    # 3) Level-1 NMOS in Xyce vs equivalent resistor in Julia
    Ix_m = simulate_tile(G, V; r_row = RW, r_col = RW, access = :mosfet, VG = VG, KP = KP, W = W_M, L = L_M, VTO = VTO)
    Ij_m = crossbar_solve(CrossbarSolver(G, TileParams(r_row = RW, r_col = RW, R_access = R_MOS)), V).I
    rel_m = 100 .* (Ij_m .- Ix_m) ./ Ix_m
    push!(err_mos, maximum(abs.(rel_m)) / 100)
    if N == 32
        append!(mos_col_errs, rel_m)
    end

    @printf("  N=%2d | err lin=%.2e sinh=%.2e mos=%.2e | Xyce %.3fs  Julia build %.4fs  solve %.5fs\n",
            N, err_lin[end], err_sinh[end], err_mos[end], tx, tb, ts)
end

# Panel A: Parity plot at N=32
p_par = scatter(Ix_parity, Ij_parity; markersize = 5.5, color = PALETTE[1],
                label = "32×32 columns",
                xlabel = "Xyce via Jyce I_col (mA)", ylabel = "MemristorODE I_col (mA)",
                title = "Exact Column-Current Parity (32×32 1T1R)", legend = :topleft)
lims = (minimum(Ix_parity) * 0.96, maximum(Ix_parity) * 1.04)
plot!(p_par, [lims[1], lims[2]], [lims[1], lims[2]]; color = :black, linestyle = :dash, label = "y = x")

# Panel B: Max relative error vs N
p_err = plot(sizes, err_lin; xscale = :log2, yscale = :log10, marker = :circle,
             color = PALETTE[3], label = "1T1R linear (exact match)",
             xlabel = "Tile size N (N × N)", ylabel = "Max relative error",
             title = "Solver Agreement vs Array Size", xticks = (sizes, string.(sizes)), legend = :right)
plot!(p_err, sizes, err_sinh; marker = :diamond, color = PALETTE[2], label = "1T1R + sinh I–V")
plot!(p_err, sizes, err_mos; marker = :square, color = PALETTE[4], label = "NMOS (Xyce) vs R_on (Julia)")
hline!(p_err, [1e-2]; color = :gray, linestyle = :dash, label = "1% target")

# Panel C: Speed benchmark
p_spd = plot(sizes, t_xyce; xscale = :log2, yscale = :log10, marker = :circle,
             color = PALETTE[4], label = "Xyce via Jyce (full run)",
             xlabel = "Tile size N (N × N)", ylabel = "Wall time (s)",
             title = "Runtime Scaling (1T1R Linear)", xticks = (sizes, string.(sizes)), legend = :topleft)
plot!(p_spd, sizes, t_jbuild; marker = :square, color = PALETTE[2], label = "Julia build + Cholesky")
plot!(p_spd, sizes, t_jsolve; marker = :diamond, color = PALETTE[1], label = "Julia solve (reused factor)")

# Panel D: Signed error distribution of NMOS-as-resistor approximation (N=32)
p_mos = histogram(mos_col_errs; bins = 12, color = PALETTE[4], alpha = 0.75, legend = false,
                  xlabel = "Relative error (I_resistor − I_NMOS) / I_NMOS (%)",
                  ylabel = "Column count",
                  title = "32×32 NMOS vs Constant R_on Error Distribution")

fig = plot(p_par, p_err, p_spd, p_mos;
           layout = (2, 2), size = (1240, 840),
           plot_title = "Jyce (Xyce C++) vs MemristorODE (Pure Julia): Accuracy & Speed",
           plot_titlefontsize = 12)
save_fig(fig, "12_jyce_vs_memristorode.png")
