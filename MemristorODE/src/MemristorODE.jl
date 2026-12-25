"""
    MemristorODE

Comprehensive memristor models for pure Julia ODE simulation.
Includes threshold-based and VTEAM models, crossbar array simulation with
non-idealities (IR drop, variability, noise), and sparse MNA solver.
"""
module MemristorODE

using DifferentialEquations
using LinearAlgebra
using SparseArrays
using Random
using Statistics
using Printf

# Export types and parameters
export ThresholdParams, VTEAMParams, CrossbarArray

# Export ODE and dynamics functions
export memristor_ode!, vteam_dynamics!, vteam_dwdt, vteam_window, check_vteam_params
export state_swing, assert_state_moved, state_extrema_tracker

# Export simulation functions
export simulate_memristor, simulate_vteam

# Export model helpers
export resistance, conductance, current

# Export window functions
export window_joglekar, window_biolek

# Export signals
export triangular_wave, sinusoidal_wave, pulse_train, pulse_train_edges

# Export crossbar functions
export simulate_crossbar_mvm, simulate_crossbar_mvm_with_ir
export solve_crossbar_mna, build_crossbar_mna_matrix
export ideal_mvm, compute_mvm_error
export get_ir_drop_map

# Export 1T1R tile (Stage 1)
export TileParams, CrossbarSolver, crossbar_solve, crossbar_read
export NoiseParams, thermal_noise_current, program_conductances

# Include sub-modules
include("models/windows.jl")
include("models/threshold.jl")
include("models/vteam.jl")
include("signals.jl")
include("crossbar.jl")
include("tile.jl")

end # module