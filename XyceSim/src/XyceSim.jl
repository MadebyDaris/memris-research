"""
    XyceSim

Julia interface for Xyce simulator via Jyce wrapper for memristor crossbar simulation.
"""
module XyceSim

using Jyce
using Printf

# Export types and functions from submodules
export MemristorParams, XyceCrossbar
export create_simulator
export create_crossbar_array, create_crossbar_array_subckt
export write_netlist
export run_crossbar, run_and_plot_crossbar
export tile_netlist, simulate_tile, mosfet_on_resistance

# Include sub-modules
include("simulator.jl")
include("netlist.jl")
include("postprocess.jl")
include("tile_netlist.jl")

# Bring the submodules' exports into XyceSim, so `using XyceSim` sees them.
using .Simulator, .Netlist, .Postprocess, .TileNetlist

end # module