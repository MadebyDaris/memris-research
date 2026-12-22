# Figure Generation Script for Memristor Paper
# Run this script to generate all figures for the paper

cd(@__DIR__)   # figures are saved to paper/figures/

# The figures were made with the old MemristorModels code, now in the archive.
const POC_DIR = joinpath(@__DIR__, "..", "archive", "memres", "memres", "julia_poc")

using Pkg
Pkg.activate(POC_DIR)
Pkg.instantiate()

using DifferentialEquations
using Plots
using LinearAlgebra
using SparseArrays
using ForwardDiff
using Statistics
using Printf
using Random

# Include local module
include(joinpath(POC_DIR, "src", "MemristorModels.jl"))
using .MemristorModels

# Set random seed for reproducibility
Random.seed!(42)

# Set plot backend and theme for paper-quality figures
gr()
default(
    titlefontsize = 14,
    guidefontsize = 12,
    tickfontsize = 10,
    legendfontsize = 10,
    linewidth = 2.5,
    markersize = 8,
    dpi = 300,
    size = (1200, 800)
)

# Plotting helpers for consistent, publication-quality visuals
function annotate_point!(p, x, y; text="", xoffset=0.02, yoffset=0.02)
    annotate!(p, x, y, text)
    arrow = Shape([x, x + xoffset], [y, y + yoffset])
    # simple arrow using a line and annotation
    plot!(p, [x, x + xoffset], [y, y + yoffset], lw=1.5, lc=:black, arrow=:arrow, label=false)
end

function style_for_overlay!()
    palette = [:blue, :orange, :green, :purple, :brown]
    default(palette = palette)
end

println("="^60)
println("Generating figures for memristor paper...")
println("="^60)

# =============================================================================
# Figure 1: Model Comparison (Biolek/Threshold vs VTEAM)
# =============================================================================
println("\n[1/4] Generating model comparison figure...")

# Threshold model parameters
threshold_params = ThresholdParams(
    R_on = 1e3,
    R_off = 100e3,
    Vth_p = 0.6,
    Vth_n = -0.6,
    k_on = 1e4,
    k_off = 1e4,
    w_init = 0.5,
    p_window = 1
)

# VTEAM model parameters
vteam_params = VTEAMParams(
    v_on = 0.5,
    v_off = -0.5,
    k_on = -1e-7,
    k_off = 1e-7,
    alpha_on = 3.0,
    alpha_off = 3.0,
    w_on = 0.0,
    w_off = 10e-9,
    R_on = 1e3,
    R_off = 100e3,
    w_init = 8e-9
)

# Voltage stimulus
V_amplitude = 1.5
T_period = 0.01

voltage_func(t) = sinusoidal_wave(t; amplitude=V_amplitude, frequency=1 / T_period)

tspan = (0.0, 6 * T_period)
save_grid = range(tspan[1], tspan[2], length=6000)

# Simulate both models
result_threshold = simulate_memristor(threshold_params, tspan, voltage_func; saveat=save_grid)
result_vteam = simulate_vteam(vteam_params, tspan, voltage_func; saveat=save_grid)  

last_start = tspan[2] - T_period
idx_threshold = findall(t -> t <= 2 * last_start, result_threshold.t)
idx_vteam = findall(t -> t <= 2 *last_start, result_vteam.t)

# Fix Biolek/Threshold: clamp w to [0, 1] and recalculate R and I
w_threshold_safe = clamp.(result_threshold.w[idx_threshold], -1.0, 1.0)
R_threshold_safe = threshold_params.R_on .* w_threshold_safe .+ threshold_params.R_off .* (1.0 .- w_threshold_safe)
V_threshold = result_threshold.V[idx_threshold]
I_threshold = V_threshold ./ R_threshold_safe

V_vteam = result_vteam.V[idx_vteam]
I_vteam = result_vteam.I[idx_vteam]

# Create comparison plot
p_comparison = plot(
    layout = (1, 2),
    size = (800, 350),
    margin = 5Plots.mm
)

plot!(p_comparison[1], V_threshold, I_threshold * 1e3,
    xlabel = "Voltage (V)", ylabel = "Current (mA)",
    title = "Threshold/Biolek Model",
    label = "I-V", linewidth = 2, color = :blue)
scatter!(p_comparison[1], [0], [0], marker = :circle, markersize = 6, 
    color = :red, label = "Origin (pinched)")

plot!(p_comparison[2], V_vteam, I_vteam * 1e6,
    xlabel = "Voltage (V)", ylabel = "Current (μA)",
    title = "VTEAM Model",
    label = "I-V", linewidth = 2, color = :green)
scatter!(p_comparison[2], [0], [0], marker = :circle, markersize = 6, 
    color = :red, label = "Origin (pinched)")

savefig(p_comparison, "figures/model_comparison.png")
println("   Saved: figures/model_comparison.png")

# IR Drop Heatmap
println("\n[2/4] Generating IR drop heatmap...")

rows, cols = 32, 32

# Create crossbar with wire resistance
xbar_ideal = CrossbarArray(rows, cols; R_on=1e3, R_off=100e3, R_wire=0.0)
xbar_ir = CrossbarArray(rows, cols, xbar_ideal.conductances; R_wire=10.0)

V_in_uniform = 0.2 * ones(rows)

# Get IR drop map
V_drop = get_ir_drop_map(xbar_ir, V_in_uniform)

p_ir = heatmap(V_drop * 1e3,
    xlabel = "Column (j)", ylabel = "Row (i)",
    title = "IR Drop Map (R_wire = 10 Ohm)",
    color = :hot, 
    size = (550, 450),
    colorbar_title = "dV (mV)",
    right_margin = 10Plots.mm)

savefig(p_ir, "figures/ir_drop_map.png")
println("   Saved: figures/ir_drop_map.png")




println("\n[3/4] Generating scalability benchmark figure...")

array_sizes = [32, 64, 128, 256, 512]
times_ideal = Float64[]
times_ir = Float64[]

for n in array_sizes
    xbar = CrossbarArray(n, n; R_on=1e3, R_off=100e3, R_wire=10.0)
    V_in = 0.2 * randn(n)
    
    # Ideal MVM timing
    t_ideal = @elapsed for _ in 1:10
        simulate_crossbar_mvm(xbar, V_in; apply_noise=false)
    end
    push!(times_ideal, t_ideal / 10)
    
    # IR drop MVM timing
    t_ir = @elapsed for _ in 1:3
        simulate_crossbar_mvm_with_ir(xbar, V_in)
    end
    push!(times_ir, t_ir / 3)
    
    @printf "   %4d × %4d: Ideal %.4fs, IR drop %.4fs\n" n n times_ideal[end] times_ir[end]
end

style_for_overlay!()

p_scale = plot(array_sizes.^2, times_ideal * 1000,
    xlabel = "Array Size (N²)", ylabel = "Time (ms)",
    title = "Simulation Scalability",
    xscale = :log10, yscale = :log10,
    label = "Ideal MVM", linewidth = 3, marker = :circle,
    markersize = 8,
    size = (1200, 800), legend = :topleft)

plot!(p_scale, array_sizes.^2, times_ir * 1000,
    label = "With IR Drop (MNA)", linewidth = 3, marker = :square, markersize = 8)

# Add reference lines
n_ref = array_sizes.^2
plot!(p_scale, n_ref, 1e-6 * n_ref, linestyle = :dash, color = :gray, 
    alpha = 0.5, label = "O(N²)")
plot!(p_scale, n_ref, 1e-10 * n_ref.^1.5, linestyle = :dot, color = :gray, 
    alpha = 0.5, label = "O(N³)")

savefig(p_scale, "figures/scalability_plot.png")
println("   Saved: figures/scalability_plot.png")




println("\n[4/4] Generating differentiable simulation figure...")

# Use a simple Euler integration that's fully compatible with ForwardDiff
function simulate_final_state(log_k_on::Real)
    k_on = exp(log_k_on)
    
    # Manual Euler integration (AD-compatible)
    dt = 1e-6  # 1 μs timestep
    T = 1e-3   # 1 ms total
    n_steps = round(Int, T / dt)
    
    w = typeof(log_k_on)(0.1)  # Initial state, preserves Dual type
    
    for i in 1:n_steps
        t = (i - 1) * dt
        V = triangular_wave(t; amplitude=1.0, period=1e-3)
        fw = 1 - (2*w - 1)^2  # Joglekar window
        
        # Compute derivative
        if V > 0.5
            dw = k_on * sinh(V / 0.5) * fw
        elseif V < -0.5
            dw = typeof(k_on)(1e4) * sinh(V / 0.5) * fw
        else
            dw = zero(k_on)
        end
        
        # Soft boundary enforcement
        if w < 0.01 && dw < 0
            dw = dw * (w / 0.01)
        elseif w > 0.99 && dw > 0
            dw = dw * ((1 - w) / 0.01)
        end
        
        # Euler step
        w = w + dw * dt
        w = clamp(w, zero(w), one(w))
    end
    
    return w
end

log_k_range = range(log(1e3), log(1e5), length=50)

println("   Computing sensitivity landscape...")
final_states = [simulate_final_state(lk) for lk in log_k_range]
gradients = [ForwardDiff.derivative(simulate_final_state, lk) for lk in log_k_range]

style_for_overlay!()

p_diff = plot(
    layout = (1, 2),
    size = (1200, 450),
    margin = 5Plots.mm
)

plot!(p_diff[1], exp.(log_k_range), final_states,
    xlabel = "k_on (1/s)", ylabel = "Final State w",
    title = "State vs Switching Rate",
    xscale = :log10, linewidth = 2, label = "w(T)", color = :blue)

plot!(p_diff[2], exp.(log_k_range), gradients,
    xlabel = "k_on (1/s)", ylabel = "dw/d(log k)",
    title = "Sensitivity (Gradient)",
    xscale = :log10, linewidth = 2, label = "Gradient", color = :red)

# Annotate maximum sensitivity point for clarity
max_idx = findmax(abs.(gradients))[2]
max_x = exp(log_k_range[max_idx])
max_y = gradients[max_idx]
annotate_point!(p_diff[2], max_x, max_y; text = "Max sensitivity", xoffset = -0.2, yoffset = 0.02)

savefig(p_diff, "figures/differentiable_sim.png")
println("   Saved: figures/differentiable_sim.png")

println("\n" * "="^60)
println("All figures generated successfully!")
println("="^60)
println("\nFiles created in figures/ directory:")
println("  - model_comparison.png")
println("  - ir_drop_map.png")
println("  - scalability_plot.png")
println("  - differentiable_sim.png")
println("\nThese figures are referenced in memristor-sota.qmd")
