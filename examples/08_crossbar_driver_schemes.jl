# 08 - Mitigating IR drop with driver & sensing schemes (single vs dual vs quad).
#
# Run: julia --project=scripts examples/08_crossbar_driver_schemes.jl
#
# Compares three physical routing topologies on a 16×16 crossbar in Jyce:
#   - Single-sided: rows driven on the left, columns sensed at the bottom
#   - Dual-sided:   rows driven on BOTH left & right, columns sensed at the bottom
#   - Quad-sided:   rows driven on BOTH sides, columns sensed at BOTH top & bottom
# Plots the 2D effective cell voltage map for each scheme and error vs r_w.

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("08: Crossbar driver & sensing schemes (single vs dual vs quad, Jyce)...")

function make_routed_crossbar(G::AbstractMatrix, V::AbstractVector, scheme::Symbol; rw = 5.0)
    N, M = size(G)
    ckt = Circuit(; title = "$(N)x$(M) routing=$scheme")
    param!(ckt, :rw => rw)
    rn(i, j) = Symbol("r$(i)_$(j)")
    cn(i, j) = Symbol("c$(i)_$(j)")

    # Wire grid
    for i in 1:N, j in 1:(M - 1)
        add!(ckt, Resistor(Symbol("RW$(i)_$(j)"), rn(i, j), rn(i, j + 1), :rw))
    end
    for j in 1:M, i in 1:(N - 1)
        add!(ckt, Resistor(Symbol("RC$(i)_$(j)"), cn(i, j), cn(i + 1, j), :rw))
    end

    # Row drivers
    for i in 1:N
        add!(ckt, VoltageSource(Symbol("VRL$i"), rn(i, 1), :gnd, DC(V[i])))
        if scheme in (:dual, :quad)
            add!(ckt, VoltageSource(Symbol("VRR$i"), rn(i, M), :gnd, DC(V[i])))
        end
    end

    # Column sensing (0 V virtual ground sources)
    for j in 1:M
        add!(ckt, VoltageSource(Symbol("VSB$j"), cn(N, j), :gnd, DC(0.0)))
        if scheme == :quad
            add!(ckt, VoltageSource(Symbol("VST$j"), cn(1, j), :gnd, DC(0.0)))
        end
    end

    # Crosspoint resistors
    for i in 1:N, j in 1:M
        add!(ckt, Resistor(Symbol("RM$(i)_$(j)"), rn(i, j), cn(i, j), 1.0 / G[i, j]))
    end

    for j in 1:M
        output!(ckt, branch_current(Symbol("VSB$j")))
        scheme == :quad && output!(ckt, branch_current(Symbol("VST$j")))
    end
    for i in 1:N, j in 1:M
        output!(ckt, voltage(rn(i, j)), voltage(cn(i, j)))
    end
    return ckt
end

function extract_col_currents(out, M, scheme::Symbol)
    if scheme == :quad
        return [out[branch_current(Symbol("VSB$j"))][end] + out[branch_current(Symbol("VST$j"))][end] for j in 1:M]
    end
    return [out[branch_current(Symbol("VSB$j"))][end] for j in 1:M]
end

N = 16
rng = MersenneTwister(123)
G = 1e-6 .+ 99e-6 .* rand(rng, N, N)
V = fill(0.2, N)
I_ideal = vec(G' * V)
sim = Simulator()

schemes = [(:single, "Single-sided (L / B)"),
           (:dual,   "Dual-sided (L+R / B)"),
           (:quad,   "Quad-sided (L+R / T+B)")]

# Panels A-C: Effective cell voltage maps at r_w = 10 Ω
rw_map = 10.0
maps = Matrix{Float64}[]
for (sc, _) in schemes
    ckt = make_routed_crossbar(G, V, sc; rw = rw_map)
    out = simulate(ckt, DCSweep(:VRL1, 0.2, 0.2, 1); sim = sim)
    vmap = [out["V(R$(i)_$(j))"][end] - out["V(C$(i)_$(j))"][end] for i in 1:N, j in 1:N]
    push!(maps, vmap)
end
vmin = minimum(minimum.(maps))
vmax = 0.2

p_maps = [heatmap(1:N, 1:N, maps[k]; yflip = true, color = :viridis, clims = (vmin, vmax),
                  xlabel = "Column", ylabel = "Row",
                  title = "$(schemes[k][2])\nmin=$(round(minimum(maps[k]), digits=3)) V, mean=$(round(mean(maps[k]), digits=3)) V",
                  colorbar_title = "V_cell (V)") for k in 1:3]

# Panel D: Mean MVM error vs wire resistance for all 3 schemes
rws = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
p_err = plot(xscale = :log10, yscale = :log10,
             xlabel = "Wire resistance r_w (Ω / cell)", ylabel = "Mean MVM relative error (%)",
             title = "16×16 IR-Drop Mitigation vs Wire Resistance", legend = :topleft)
for (k, (sc, lbl)) in enumerate(schemes)
    ckt = make_routed_crossbar(G, V, sc; rw = 1.0)
    sw = sweep(ckt, DCSweep(:VRL1, 0.2, 0.2, 1), :rw => rws; sim = sim)
    errs = [100 * mean(abs.(extract_col_currents(out, N, sc) .- I_ideal) ./ I_ideal) for (_, out) in sw]
    plot!(p_err, rws, errs; color = PALETTE[k], marker = :circle, label = lbl)
end
hline!(p_err, [5.0]; color = :gray, linestyle = :dash, label = "5% budget")

fig = plot(p_maps[1], p_maps[2], p_maps[3], p_err;
           layout = (2, 2), size = (1240, 860),
           plot_title = "IR-Drop Mitigation: Single vs Dual vs Quad-Sided Routing (16×16, Jyce + Xyce)",
           plot_titlefontsize = 12)
save_fig(fig, "08_driver_sensing_schemes.png")
