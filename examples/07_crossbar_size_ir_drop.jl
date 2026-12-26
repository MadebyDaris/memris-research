# 07 - Crossbar size, aspect ratio & wire-resistance scaling of IR drop in Jyce.
#
# Run: julia --project=scripts examples/07_crossbar_size_ir_drop.jl
#
# Plays around with crossbar dimensions in Xyce via Jyce:
#   - Square arrays N×N for N = 4, 8, 16, 32, 64 (passive vs 1T1R NMOS)
#   - Rectangular aspect ratios at constant area (256 cells: 4×64, 8×32, 16×16, 32×8, 64×4)
#   - Wire resistance sweep via Jyce `sweep`

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("07: Crossbar size, aspect ratio & IR-drop scaling (Jyce)...")

function make_read_tile(G::AbstractMatrix, V::AbstractVector; use_1t1r::Bool = true, rw = 1.0, vg = 1.2)
    N, M = size(G)
    ckt = Circuit(; title = "$(N)x$(M) IR-drop tile (1T1R=$(use_1t1r))")
    param!(ckt, :rw => rw)
    if use_1t1r
        add!(ckt, Model(:nacc, :NMOS; LEVEL = 1, KP = 200e-6, VTO = 0.4))
        add!(ckt, VoltageSource(:VG, :wl, :gnd, DC(vg)))
    end
    rn(i, j) = Symbol("r$(i)_$(j)")
    cn(i, j) = Symbol("c$(i)_$(j)")
    for i in 1:N
        add!(ckt, VoltageSource(Symbol("VR$i"), rn(i, 1), :gnd, DC(V[i])))
        for j in 1:(M - 1)
            add!(ckt, Resistor(Symbol("RW$(i)_$(j)"), rn(i, j), rn(i, j + 1), :rw))
        end
    end
    for j in 1:M
        for i in 1:(N - 1)
            add!(ckt, Resistor(Symbol("RC$(i)_$(j)"), cn(i, j), cn(i + 1, j), :rw))
        end
        add!(ckt, VoltageSource(Symbol("VS$j"), cn(N, j), :gnd, DC(0.0)))
    end
    for i in 1:N, j in 1:M
        if use_1t1r
            m = Symbol("m$(i)_$(j)")
            add!(ckt, MOSFET(Symbol("A$(i)_$(j)"), rn(i, j), :wl, m, :gnd, :nacc; w = 1e-6, l = 0.32e-6))
            add!(ckt, Resistor(Symbol("RM$(i)_$(j)"), m, cn(i, j), 1.0 / G[i, j]))
        else
            add!(ckt, Resistor(Symbol("RM$(i)_$(j)"), rn(i, j), cn(i, j), 1.0 / G[i, j]))
        end
    end
    output!(ckt, (branch_current(Symbol("VS$j")) for j in 1:M)...)
    return ckt
end

col_currents(out, M) = [out[branch_current(Symbol("VS$j"))][end] for j in 1:M]
sim = Simulator()

# Part A: Square scaling N = 4, 8, 16, 32, 64 (passive vs 1T1R) at r_w = 2 Ω
sq_sizes = [4, 8, 16, 32, 64]
rw_fixed = 2.0
err_pass = Float64[]
err_1t1r = Float64[]
col_profiles = Dict{Int,Vector{Float64}}()

for N in sq_sizes
    rng = MersenneTwister(200 + N)
    G = 1e-6 .+ 99e-6 .* rand(rng, N, N)
    V = fill(0.2, N)

    for (use_1t1r, store) in ((false, err_pass), (true, err_1t1r))
        ckt = make_read_tile(G, V; use_1t1r = use_1t1r, rw = rw_fixed)
        dcs = use_1t1r ? DCSweep(:VG, 1.2, 1.2, 1) : DCSweep(:VR1, 0.2, 0.2, 1)
        sw = sweep(ckt, dcs, :rw => [1e-6, rw_fixed]; sim = sim)
        Iref = col_currents(sw[1][2], N)
        Iact = col_currents(sw[2][2], N)
        push!(store, 100 * mean(abs.(Iact .- Iref) ./ abs.(Iref)))
        if use_1t1r
            col_profiles[N] = Iact ./ Iref
        end
    end
end

p_sz = plot(sq_sizes, err_pass; xscale = :log2, yscale = :log10, marker = :circle,
            color = PALETTE[4], label = "0T1R (passive)",
            xlabel = "Square array size N (N × N)", ylabel = "Mean IR-drop error (%)",
            title = "IR-Drop Error vs Size (r_w = $(rw_fixed) Ω)",
            xticks = (sq_sizes, string.(sq_sizes)), legend = :topleft)
plot!(p_sz, sq_sizes, err_1t1r; marker = :square, color = PALETTE[1], label = "1T1R (NMOS)")
hline!(p_sz, [1.0, 5.0]; color = :gray, linestyle = :dash, label = "1% / 5% target")

# Part B: Normalized column current profile across column index (1T1R)
p_prof = plot(xlabel = "Normalized column position (j / N)", ylabel = "I_col / I_ideal",
              title = "1T1R Column Current Sag (r_w = $(rw_fixed) Ω)", legend = :bottomleft)
for (k, N) in enumerate(sq_sizes)
    plot!(p_prof, range(0, 1, length = N), col_profiles[N];
          color = PALETTE[k], label = "$(N)×$(N)")
end

# Part C: Rectangular aspect ratios at constant 256 cells (4×64 .. 64×4)
aspects = [(4, 64), (8, 32), (16, 16), (32, 8), (64, 4)]
asp_lbls = ["$(r)×$(c)" for (r, c) in aspects]
asp_err_pass = Float64[]
asp_err_1t1r = Float64[]
for (idx, (N, M)) in enumerate(aspects)
    rng = MersenneTwister(900 + idx)
    G = 1e-6 .+ 99e-6 .* rand(rng, N, M)
    V = fill(0.2, N)
    for (use_1t1r, store) in ((false, asp_err_pass), (true, asp_err_1t1r))
        ckt = make_read_tile(G, V; use_1t1r = use_1t1r, rw = 2.0)
        dcs = use_1t1r ? DCSweep(:VG, 1.2, 1.2, 1) : DCSweep(:VR1, 0.2, 0.2, 1)
        sw = sweep(ckt, dcs, :rw => [1e-6, 2.0]; sim = sim)
        Iref = col_currents(sw[1][2], M)
        Iact = col_currents(sw[2][2], M)
        push!(store, 100 * mean(abs.(Iact .- Iref) ./ abs.(Iref)))
    end
end
xs_asp = 1:length(aspects)
p_asp = bar(xs_asp .- 0.19, asp_err_pass; bar_width = 0.36, color = PALETTE[4],
            label = "0T1R (passive)",
            xticks = (xs_asp, asp_lbls),
            xlabel = "Array shape N×M (256 cells constant)", ylabel = "Mean IR-drop error (%)",
            title = "Aspect Ratio Effect at Fixed Area (256 cells)", legend = :top)
bar!(p_asp, xs_asp .+ 0.19, asp_err_1t1r; bar_width = 0.36, color = PALETTE[1],
     label = "1T1R (NMOS)")

# Part D: Wire resistance sweep on a 16×16 1T1R vs 0T1R tile
rws = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
rng = MersenneTwister(42)
G16 = 1e-6 .+ 99e-6 .* rand(rng, 16, 16)
V16 = fill(0.2, 16)
p_rw = plot(xscale = :log10, yscale = :log10,
            xlabel = "Wire resistance r_w (Ω / cell)", ylabel = "Mean IR-drop error (%)",
            title = "16×16 Error vs Wire Resistance (Jyce sweep)", legend = :topleft)
for (use_1t1r, col, lbl) in ((false, PALETTE[4], "0T1R (passive)"), (true, PALETTE[1], "1T1R (NMOS)"))
    ckt = make_read_tile(G16, V16; use_1t1r = use_1t1r, rw = 1.0)
    dcs = use_1t1r ? DCSweep(:VG, 1.2, 1.2, 1) : DCSweep(:VR1, 0.2, 0.2, 1)
    sw = sweep(ckt, dcs, :rw => vcat([1e-6], rws); sim = sim)
    Iref = col_currents(sw[1][2], 16)
    errs = [100 * mean(abs.(col_currents(sw[k+1][2], 16) .- Iref) ./ abs.(Iref)) for k in 1:length(rws)]
    plot!(p_rw, rws, errs; color = col, marker = :circle, label = lbl)
end

fig = plot(p_sz, p_prof, p_asp, p_rw;
           layout = (2, 2), size = (1240, 860),
           plot_title = "Crossbar Size, Aspect Ratio & Wire-Resistance Scaling (Jyce + Xyce)",
           plot_titlefontsize = 12)
save_fig(fig, "07_crossbar_size_ir_drop.png")
