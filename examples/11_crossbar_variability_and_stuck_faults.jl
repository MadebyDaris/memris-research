# 11 - Non-idealities Monte Carlo: variability, stuck-at faults, quantization & on/off ratio.
#
# Run: julia --project=scripts examples/11_crossbar_variability_and_stuck_faults.jl
#
# Quantifies how four physical RRAM imperfections degrade 16×16 MVM accuracy in Jyce:
#   A. Device-to-device variability (σ_G from 0% to 30%)
#   B. Stuck-at-ON (LRS) vs Stuck-at-OFF (HRS) fault rate (0% to 20%)
#   C. Conductance bit precision (1, 2, 3, 4, 6-bit, analog)
#   D. Memory window / on-off ratio (G_max / G_min from 2 to 1000)

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("11: Crossbar variability, stuck-at faults, quantization & on/off ratio (Jyce)...")

const N = 16
const G_MAX = 100e-6
const G_MIN = 1e-6
const VREAD = 0.2

function eval_crossbar_xyce(G::AbstractMatrix, V::AbstractVector, sim::Simulator)
    rows, cols = size(G)
    ckt = Circuit(; title = "$(rows)x$(cols) non-ideality test")
    for i in 1:rows
        add!(ckt, VoltageSource(Symbol("VR$i"), Symbol("w$i"), :gnd, DC(V[i])))
    end
    for j in 1:cols
        add!(ckt, VoltageSource(Symbol("VS$j"), Symbol("b$j"), :gnd, DC(0.0)))
        output!(ckt, branch_current(Symbol("VS$j")))
    end
    for i in 1:rows, j in 1:cols
        add!(ckt, Resistor(Symbol("R$(i)_$(j)"), Symbol("w$i"), Symbol("b$j"), 1.0 / G[i, j]))
    end
    out = simulate(ckt, DCSweep(:VR1, V[1], V[1], 1); sim = sim)
    return [out[branch_current(Symbol("VS$j"))][end] for j in 1:cols]
end

sim = Simulator()
rng = MersenneTwister(77)
G_target = G_MIN .+ (G_MAX - G_MIN) .* rand(rng, N, N)
V_in = VREAD .* rand(rng, N)
I_ref = eval_crossbar_xyce(G_target, V_in, sim)
rel_err(I) = 100 * norm(I .- I_ref) / norm(I_ref)
n_trials = 10

# Panel A: Device-to-device variability σ_G
sigmas = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
var_mean = Float64[]
var_std = Float64[]
for s in sigmas
    errs = Float64[]
    for tr in 1:n_trials
        trng = MersenneTwister(1000 + tr)
        Gp = clamp.(G_target .* (1.0 .+ s .* randn(trng, N, N)), G_MIN, G_MAX)
        push!(errs, rel_err(eval_crossbar_xyce(Gp, V_in, sim)))
    end
    push!(var_mean, mean(errs))
    push!(var_std, std(errs))
end
p_var = plot(sigmas .* 100, var_mean; ribbon = var_std, fillalpha = 0.2,
             marker = :circle, color = PALETTE[1], label = "mean ± 1σ (10 trials)",
             xlabel = "Device-to-device variability σ_G (%)", ylabel = "MVM Relative Error (%)",
             title = "Device-to-Device Conductance Variability", legend = :topleft)

# Panel B: Stuck-at-ON vs Stuck-at-OFF faults
rates = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
sa1_m, sa0_m = Float64[], Float64[]
for r in rates
    e1, e0 = Float64[], Float64[]
    for tr in 1:n_trials
        trng = MersenneTwister(2000 + tr)
        mask = rand(trng, N, N) .< r
        G1 = copy(G_target); G1[mask] .= G_MAX
        G0 = copy(G_target); G0[mask] .= G_MIN
        push!(e1, rel_err(eval_crossbar_xyce(G1, V_in, sim)))
        push!(e0, rel_err(eval_crossbar_xyce(G0, V_in, sim)))
    end
    push!(sa1_m, mean(e1))
    push!(sa0_m, mean(e0))
end
p_fault = plot(rates .* 100, sa1_m; marker = :circle, color = PALETTE[4], label = "Stuck-at-ON (G_max)",
               xlabel = "Fault rate (%)", ylabel = "MVM Relative Error (%)",
               title = "Stuck-At Fault Sensitivity (16×16)", legend = :topleft)
plot!(p_fault, rates .* 100, sa0_m; marker = :square, color = PALETTE[2], label = "Stuck-at-OFF (G_min)")

# Panel C: Conductance quantization (bits per cell)
bits_list = [1, 2, 3, 4, 5, 6]
q_errs = Float64[]
for b in bits_list
    lvls = 2^b
    step = (G_MAX - G_MIN) / (lvls - 1)
    Gq = G_MIN .+ round.((G_target .- G_MIN) ./ step) .* step
    push!(q_errs, rel_err(eval_crossbar_xyce(Gq, V_in, sim)))
end
p_quant = bar(string.(bits_list) .* "-bit", q_errs; color = PALETTE[3], legend = false,
              xlabel = "Conductance precision (levels = 2ᵇ)", ylabel = "MVM Relative Error (%)",
              title = "Multi-Level Quantization Error")
for (k, e) in enumerate(q_errs)
    annotate!(p_quant, k, e + maximum(q_errs) * 0.04, text(@sprintf("%.1f%%", e), 8, :black))
end

# Panel D: On/Off ratio (G_max / G_min) effect on normalized weight encoding error
onoffs = [2, 5, 10, 20, 50, 100, 1000]
W_norm = rand(MersenneTwister(99), N, N)
W_ideal = vec(W_norm' * V_in)
oo_errs = Float64[]
for oo in onoffs
    gmin = G_MAX / oo
    Genc = gmin .+ (G_MAX - gmin) .* W_norm
    I_meas = eval_crossbar_xyce(Genc, V_in, sim)
    # Subtract ideal offset only? Compare uncalibrated normalized estimate
    W_est = I_meas ./ G_MAX
    push!(oo_errs, 100 * norm(W_est .- W_ideal) / norm(W_ideal))
end
p_oo = plot(onoffs, oo_errs; xscale = :log10, yscale = :log10,
            marker = :diamond, markersize = 6, color = PALETTE[5], legend = false,
            xlabel = "Memory window (G_max / G_min)", ylabel = "Uncalibrated MVM Error (%)",
            title = "Finite On/Off Ratio Leakage Floor")

fig = plot(p_var, p_fault, p_quant, p_oo;
           layout = (2, 2), size = (1240, 840),
           plot_title = "16×16 Crossbar Reliability: Variability, Faults, Precision & On/Off Ratio (Jyce)",
           plot_titlefontsize = 12)
save_fig(fig, "11_variability_faults_quantization.png")
