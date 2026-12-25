"""
    XyceSim.TileNetlist

Xyce netlists of a 1T1R crossbar tile in read (MVM) mode: the reference for the
MemristorODE tile solver (`CrossbarSolver`). Same layout, node for node: driver at
the left end of each row, one wire resistor per cell pitch, access device and RRAM
in series at each cross-point, columns sensed at the bottom by a 0 V source
(ideal TIA), whose current Xyce reports exactly.
"""
module TileNetlist

using Jyce
using Printf

export tile_netlist, simulate_tile, mosfet_on_resistance

"""
    mosfet_on_resistance(; KP, W, L, VTO, VGS)

Small-signal triode resistance at V_DS = 0 of a level-1 NMOS:
`1 / (KP (W/L) (VGS - VTO))`. Use it to choose a resistor that stands in for the
access transistor.
"""
mosfet_on_resistance(; KP, W, L, VTO, VGS) = 1 / (KP * (W / L) * (VGS - VTO))

"""
    tile_netlist(G, V; r_row = 1.0, r_col = 1.0, R_access = 0.0, V0 = Inf,
                 access = :resistor, VG = 1.2, KP = 200e-6, W = 1e-6, L = 0.32e-6, VTO = 0.4)

Netlist text (no title line: Jyce adds it) for one read of an `N x M` tile with
RRAM conductances `G` (S) and row inputs `V` (V). A single-point `.DC` sweep gives
the operating point; the output columns are `I(VS_j)`, the column currents (A).

- `access = :resistor`: the access transistor is the resistor `R_access`
  (0 = passive array). This is what `CrossbarSolver` models.
- `access = :mosfet`: a level-1 NMOS per cell, drain on the row line, source on the
  RRAM, gate at `VG`, bulk at ground, with `KP`, `W`, `L`, `VTO`. Its resistance
  depends on the cell's voltages (V_GS drops as the source rises), which a fixed
  resistor cannot capture: compare the two to see how good the approximation is.
- `V0 < Inf`: sinh RRAM, `I = G V0 sinh(V/V0)`, as a behavioural source.
"""
function tile_netlist(G::AbstractMatrix, V::AbstractVector; r_row = 1.0, r_col = 1.0, R_access = 0.0,
                      V0 = Inf, access::Symbol = :resistor, VG = 1.2, KP = 200e-6, W = 1e-6,
                      L = 0.32e-6, VTO = 0.4)
    N, M = size(G)
    length(V) == N || throw(DimensionMismatch("V has length $(length(V)), G has $N rows"))
    access in (:resistor, :mosfet) || throw(ArgumentError("access must be :resistor or :mosfet"))
    rn(i, j) = r_row == 0 ? "r_$(i)_1" : "r_$(i)_$(j)"
    cn(i, j) = r_col == 0 ? "c_$(N)_$(j)" : "c_$(i)_$(j)"
    has_access = access === :mosfet || R_access > 0
    tn(i, j) = has_access ? "m_$(i)_$(j)" : rn(i, j)

    io = IOBuffer()
    println(io, "* 1T1R tile read, $(N) x $(M), access = $(access)")
    for i in 1:N
        @printf(io, "VR_%d %s 0 DC %.17g\n", i, rn(i, 1), V[i])
    end
    for j in 1:M
        println(io, "VS_$(j) $(cn(N, j)) 0 DC 0")
    end
    if r_row > 0
        for i in 1:N, j in 1:M-1
            @printf(io, "RW_%d_%d %s %s %.17g\n", i, j, rn(i, j), rn(i, j + 1), r_row)
        end
    end
    if r_col > 0
        for j in 1:M, i in 1:N-1
            @printf(io, "RC_%d_%d %s %s %.17g\n", i, j, cn(i, j), cn(i + 1, j), r_col)
        end
    end
    if access === :mosfet
        @printf(io, "VG vg 0 DC %.17g\n", VG)
        @printf(io, ".MODEL NACC NMOS (LEVEL=1 KP=%.17g VTO=%.17g)\n", KP, VTO)
        for i in 1:N, j in 1:M
            @printf(io, "MA_%d_%d %s vg %s 0 NACC W=%.17g L=%.17g\n", i, j, rn(i, j), tn(i, j), W, L)
        end
    elseif R_access > 0
        for i in 1:N, j in 1:M
            @printf(io, "RA_%d_%d %s %s %.17g\n", i, j, rn(i, j), tn(i, j), R_access)
        end
    end
    for i in 1:N, j in 1:M
        if isinf(V0)
            @printf(io, "RM_%d_%d %s %s %.17g\n", i, j, tn(i, j), cn(i, j), 1 / G[i, j])
        else
            @printf(io, "BM_%d_%d %s %s I={%.17g*%.17g*sinh(V(%s,%s)/%.17g)}\n",
                    i, j, tn(i, j), cn(i, j), G[i, j], V0, tn(i, j), cn(i, j), V0)
        end
    end
    @printf(io, ".DC VR_1 %.17g %.17g 1\n", V[1], V[1])
    print(io, ".PRINT DC FORMAT=CSV")
    for j in 1:M
        print(io, j % 8 == 1 ? "\n+ " : " ", "I(VS_$(j))")
    end
    println(io)
    println(io, ".END")
    return String(take!(io))
end

"""
    simulate_tile(G, V; kwargs...)

Run [`tile_netlist`](@ref) in Xyce (through Jyce) and return the column currents
(A), length `M`.
"""
function simulate_tile(G::AbstractMatrix, V::AbstractVector; kwargs...)
    out = Jyce.simulate(tile_netlist(G, V; kwargs...))
    out.success || error("Xyce run failed: $(out.error_message)")
    d = out.data
    return [d[end, "I(VS_$(j))"] for j in 1:size(G, 2)]
end

end # module
