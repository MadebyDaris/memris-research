# 1T1R crossbar tile: the circuit solve of an analog MVM read, and its noise sources.
#
# Supersedes the solver in crossbar.jl for Stage 1 (exact voltage sources, access
# transistors, factorization reuse, nonlinear cells, per-cell noise).

"""
    TileParams(; r_row = 1.0, r_col = 1.0, R_access = 0.0, V0 = Inf)

Circuit parameters of a crossbar tile in read (MVM) mode.

Layout, with every access transistor on:

    row i:  V_i ──●── r_row ──●── r_row ──●  ...      driver at the left end, node (i, 1)
                  │           │           │
                R_access    R_access    R_access      access transistor (1T), on ≈ resistor
                  │           │           │
                 G_i1        G_i2        G_i3         RRAM (1R)
                  │           │           │
    column j:     ●  (i, j) ── r_col ── (i+1, j) ... (N, j) ── virtual ground (ideal TIA, 0 V)

Column currents are sensed at the bottom of each column, node (N, j).

- `r_row`, `r_col`: wire resistance per cell pitch along a row and a column (Ω).
  0 means an ideal wire.
- `R_access`: on-resistance of the access transistor (Ω). 0 gives a passive (0T1R) array.
- `V0`: RRAM I–V nonlinearity, `I = G V0 sinh(V/V0)`. `Inf` means linear, `I = G V`.
  `G` is then the small-signal conductance at V = 0.
"""
Base.@kwdef struct TileParams
    r_row::Float64 = 1.0
    r_col::Float64 = 1.0
    R_access::Float64 = 0.0
    V0::Float64 = Inf
end

# Node codes: u > 0 is an unknown node voltage; -i (1 <= i <= N) is driven row i
# (value V_i); -(N + j) is the virtual ground of column j (value 0).
struct _Elem
    a::Int
    b::Int
    g::Float64          # conductance; for a cell, its G
    cell::Int           # 0 for a wire or access resistor, else the linear index of the cell
end

"""
    CrossbarSolver(G, p::TileParams = TileParams())

Assemble the nodal equations of an `N x M` tile with RRAM conductances `G`
(rows = inputs, columns = outputs; siemens). For linear cells the matrix is
factorized once (sparse Cholesky), so every read afterwards is one cheap solve:
build one solver per programmed `G` and call [`crossbar_solve`](@ref) or
[`crossbar_read`](@ref) many times.
"""
struct CrossbarSolver
    G::Matrix{Float64}
    p::TileParams
    N::Int
    M::Int
    nu::Int                                  # number of unknown nodes
    elems::Vector{_Elem}
    top::Matrix{Int}                         # node code above each RRAM
    bot::Matrix{Int}                         # node code below each RRAM
    A::SparseMatrixCSC{Float64,Int}          # linear system (cells as G) on unknowns
    B::SparseMatrixCSC{Float64,Int}          # A x = B V
    Cu::SparseMatrixCSC{Float64,Int}         # column currents I = Cu x + Ck V
    Ck::SparseMatrixCSC{Float64,Int}
    Ru::SparseMatrixCSC{Float64,Int}         # source currents I_in = Ru x + Rk V
    Rk::SparseMatrixCSC{Float64,Int}
    F::Any                                   # factorization of A, or nothing
end

function CrossbarSolver(G::AbstractMatrix{<:Real}, p::TileParams = TileParams())
    N, M = size(G)
    all(>=(0), G) || throw(ArgumentError("conductances must be >= 0"))
    p.r_row >= 0 && p.r_col >= 0 && p.R_access >= 0 ||
        throw(ArgumentError("resistances must be >= 0"))
    p.V0 > 0 || throw(ArgumentError("V0 must be > 0 (Inf for linear cells)"))

    nu = 0
    newnode() = (nu += 1)
    # row-line nodes: with r_row = 0 the whole row sits at V_i
    rown = [j == 1 || p.r_row == 0 ? -i : 0 for i in 1:N, j in 1:M]
    for i in 1:N, j in 1:M
        rown[i, j] == 0 && (rown[i, j] = newnode())
    end
    # column-line nodes: with r_col = 0 the whole column sits at virtual ground
    coln = [i == N || p.r_col == 0 ? -(N + j) : 0 for i in 1:N, j in 1:M]
    for i in 1:N, j in 1:M
        coln[i, j] == 0 && (coln[i, j] = newnode())
    end
    # node between access transistor and RRAM
    top = p.R_access > 0 ? [newnode() for i in 1:N, j in 1:M] : copy(rown)

    elems = _Elem[]
    if p.r_row > 0
        for i in 1:N, j in 1:M-1
            push!(elems, _Elem(rown[i, j], rown[i, j+1], 1 / p.r_row, 0))
        end
    end
    if p.r_col > 0
        for j in 1:M, i in 1:N-1
            push!(elems, _Elem(coln[i, j], coln[i+1, j], 1 / p.r_col, 0))
        end
    end
    if p.R_access > 0
        for i in 1:N, j in 1:M
            push!(elems, _Elem(rown[i, j], top[i, j], 1 / p.R_access, 0))
        end
    end
    for j in 1:M, i in 1:N
        push!(elems, _Elem(top[i, j], coln[i, j], G[i, j], (j - 1) * N + i))
    end

    A, B, Cu, Ck, Ru, Rk = _assemble(elems, nu, N, M, e -> e.g)
    F = (isinf(p.V0) && nu > 0) ? cholesky(Symmetric(A)) : nothing
    return CrossbarSolver(Matrix{Float64}(G), p, N, M, nu, elems, top, coln, A, B, Cu, Ck, Ru, Rk, F)
end

# Stamp every element with conductance gfun(e) into the unknown-node system and the
# output maps. Currents into column grounds and out of row drivers are linear in (x, V).
function _assemble(elems, nu, N, M, gfun)
    Ai, Aj, Av = Int[], Int[], Float64[]
    Bi, Bj, Bv = Int[], Int[], Float64[]
    Cui, Cuj, Cuv, Cki, Ckj, Ckv = Int[], Int[], Float64[], Int[], Int[], Float64[]
    Rui, Ruj, Ruv, Rki, Rkj, Rkv = Int[], Int[], Float64[], Int[], Int[], Float64[]
    for e in elems
        g = gfun(e)
        for (x, y) in ((e.a, e.b), (e.b, e.a))
            if x > 0
                push!(Ai, x); push!(Aj, x); push!(Av, g)
                if y > 0
                    push!(Ai, x); push!(Aj, y); push!(Av, -g)
                elseif -y <= N
                    push!(Bi, x); push!(Bj, -y); push!(Bv, g)
                end
            elseif -x > N                      # x is the ground of column j: current g*(V_y - 0) flows in
                j = -x - N
                y > 0 ? (push!(Cui, j); push!(Cuj, y); push!(Cuv, g)) :
                -y <= N ? (push!(Cki, j); push!(Ckj, -y); push!(Ckv, g)) : nothing
            else                               # x is driven row i: current g*(V_i - V_y) flows out of it
                i = -x
                push!(Rki, i); push!(Rkj, i); push!(Rkv, g)
                y > 0 ? (push!(Rui, i); push!(Ruj, y); push!(Ruv, -g)) :
                -y <= N ? (push!(Rki, i); push!(Rkj, -y); push!(Rkv, -g)) : nothing
            end
        end
    end
    return (sparse(Ai, Aj, Av, nu, nu), sparse(Bi, Bj, Bv, nu, N),
            sparse(Cui, Cuj, Cuv, M, nu), sparse(Cki, Ckj, Ckv, M, N),
            sparse(Rui, Ruj, Ruv, N, nu), sparse(Rki, Rkj, Rkv, N, N))
end

_nodev(code, x, V, N) = code > 0 ? x[code] : (-code <= N ? V[-code] : 0.0)

"""
    crossbar_solve(s::CrossbarSolver, V; tol = 1e-12, maxiter = 50)

Noise-free read with input voltages `V` (length `N`, volts). Returns a named tuple:

- `I`: column currents (A), length `M`;
- `I_in`: current drawn from each row driver (A), length `N`;
- `V_cell`: voltage across each RRAM (`N x M`), for read-disturb and noise analysis;
- `I_cell`: current through each RRAM (`N x M`).

`V` may also be an `N x K` matrix of `K` inputs (linear cells only); then only `I`
(`M x K`) and `I_in` (`N x K`) are returned.

Nonlinear cells (`V0 < Inf`) are solved by Newton iteration from the linear
solution; `tol` is on the largest node-voltage update (V).
"""
function crossbar_solve(s::CrossbarSolver, V::AbstractMatrix{<:Real}; kwargs...)
    isinf(s.p.V0) || throw(ArgumentError("batched inputs need linear cells (V0 = Inf)"))
    size(V, 1) == s.N || throw(DimensionMismatch("V has $(size(V, 1)) rows, tile has $(s.N)"))
    Vf = Matrix{Float64}(V)
    x = s.nu > 0 ? s.F \ Matrix(s.B * Vf) : zeros(0, size(V, 2))
    return (I = s.Cu * x + s.Ck * Vf, I_in = s.Ru * x + s.Rk * Vf)
end

function crossbar_solve(s::CrossbarSolver, V::AbstractVector{<:Real}; tol = 1e-12, maxiter = 50)
    length(V) == s.N || throw(DimensionMismatch("V has length $(length(V)), tile has $(s.N) rows"))
    Vf = Vector{Float64}(V)
    if isinf(s.p.V0)
        x = s.nu > 0 ? s.F \ (s.B * Vf) : Float64[]
        I, I_in = s.Cu * x + s.Ck * Vf, s.Ru * x + s.Rk * Vf
        Vc = [_nodev(s.top[i, j], x, Vf, s.N) - _nodev(s.bot[i, j], x, Vf, s.N) for i in 1:s.N, j in 1:s.M]
        return (I = I, I_in = I_in, V_cell = Vc, I_cell = s.G .* Vc)
    end
    return _solve_nonlinear(s, Vf, tol, maxiter)
end

# Newton on the node equations. Each cell is replaced by its companion model:
# conductance g_d = G cosh(v/V0) plus a current source I(v) - g_d v.
function _solve_nonlinear(s::CrossbarSolver, V, tol, maxiter)
    N, M, V0 = s.N, s.M, s.p.V0
    x = s.nu > 0 ? cholesky(Symmetric(s.A)) \ (s.B * V) : Float64[]   # linear start
    vcell(e, x) = _nodev(e.a, x, V, N) - _nodev(e.b, x, V, N)
    gd(e, x) = e.cell == 0 ? e.g : e.g * cosh(vcell(e, x) / V0)
    icell(v, g) = g * V0 * sinh(v / V0)
    converged = s.nu == 0
    for _ in 1:maxiter
        converged && break
        A, B, _, _, _, _ = _assemble(s.elems, s.nu, N, M, e -> gd(e, x))
        # residual: KCL with the true cell currents
        r = zeros(s.nu)
        for e in s.elems
            v = vcell(e, x)
            i = e.cell == 0 ? e.g * v : icell(v, e.g)
            e.a > 0 && (r[e.a] += i)
            e.b > 0 && (r[e.b] -= i)
        end
        dx = cholesky(Symmetric(A)) \ (-r)
        x .+= dx
        converged = maximum(abs, dx) < tol
    end
    converged || error("nonlinear crossbar solve did not converge in $maxiter iterations")
    I, I_in = zeros(M), zeros(N)
    Vc, Ic = zeros(N, M), zeros(N, M)
    for e in s.elems
        v = vcell(e, x)
        i = e.cell == 0 ? e.g * v : icell(v, e.g)     # current from a to b
        if e.cell > 0
            Vc[e.cell] = v
            Ic[e.cell] = i
        end
        -e.b > N && (I[-e.b - N] += i)
        -e.a > N && (I[-e.a - N] -= i)
        e.a < 0 && -e.a <= N && (I_in[-e.a] += i)
        e.b < 0 && -e.b <= N && (I_in[-e.b] -= i)
    end
    return (I = I, I_in = I_in, V_cell = Vc, I_cell = Ic)
end

"""
    NoiseParams(; sigma_read = 0.0, read_noise = :first_order, sigma_out = 0.0,
                  bandwidth = 0.0, temperature = 300.0)

Noise sources of one read. Programming error is not here: it is fixed once the
tile is programmed, so apply it with [`program_conductances`](@ref) and build the
solver from the result.

- `sigma_read`: read noise, relative, independent for every cell on every read:
  `G -> G (1 + sigma_read * randn)`.
- `read_noise`: `:first_order` adds `sum_i dI_ij` with each cell's current change at
  its noise-free operating point (no refactorization: cheap, accurate while
  `sigma_read` is small and the wires are good); `:exact` re-solves the circuit with
  the perturbed conductances (one factorization per read).
- `sigma_out`: additive noise at each column output, A rms (TIA / ADC input noise).
- `bandwidth`: if > 0, adds the thermal (Johnson) noise of the cells,
  `sqrt(4 k T Δf sum_i g_ij)` A rms per column, where `g_ij` is the cell branch
  conductance (RRAM in series with the access transistor). Wire resistors are
  ignored (valid while r_wire ≪ cell resistance).
- `temperature`: K, for the thermal noise.
"""
Base.@kwdef struct NoiseParams
    sigma_read::Float64 = 0.0
    read_noise::Symbol = :first_order
    sigma_out::Float64 = 0.0
    bandwidth::Float64 = 0.0
    temperature::Float64 = 300.0
end

const BOLTZMANN = 1.380649e-23

"""
    thermal_noise_current(s::CrossbarSolver; bandwidth, temperature = 300.0)

RMS thermal noise current at each column output (A), from the cell branches:
`sqrt(4 k T Δf sum_i g_ij)` with `g_ij = G_ij / (1 + G_ij R_access)`.
"""
function thermal_noise_current(s::CrossbarSolver; bandwidth::Real, temperature::Real = 300.0)
    g = s.G ./ (1 .+ s.G .* s.p.R_access)
    return sqrt.(4 * BOLTZMANN * temperature * bandwidth .* vec(sum(g; dims = 1)))
end

"""
    crossbar_read(s::CrossbarSolver, V; noise = NoiseParams(), rng = Random.default_rng())

One read with input voltages `V`: the noise-free solve of [`crossbar_solve`](@ref)
plus the noise sources in `noise`. Returns the column currents (A). Pass a seeded
`rng` for reproducible results.
"""
function crossbar_read(s::CrossbarSolver, V::AbstractVector{<:Real};
                       noise::NoiseParams = NoiseParams(), rng::AbstractRNG = Random.default_rng())
    noise.read_noise in (:first_order, :exact) ||
        throw(ArgumentError("read_noise must be :first_order or :exact, got $(repr(noise.read_noise))"))
    if noise.sigma_read > 0 && noise.read_noise === :exact
        Gr = max.(s.G .* (1 .+ noise.sigma_read .* randn(rng, s.N, s.M)), 0.0)
        I = crossbar_solve(CrossbarSolver(Gr, s.p), V).I
    else
        r = crossbar_solve(s, V)
        I = copy(r.I)
        if noise.sigma_read > 0
            # dI_cell/dG at the operating point, with the access resistor in series:
            # dI = dG * (I_cell / G) / (1 + g_d R_access), g_d = G cosh(v/V0)
            gd = isinf(s.p.V0) ? s.G : s.G .* cosh.(r.V_cell ./ s.p.V0)
            dG = s.G .* noise.sigma_read .* randn(rng, s.N, s.M)
            per_g = ifelse.(s.G .> 0, r.I_cell ./ max.(s.G, floatmin()), r.V_cell)
            I .+= vec(sum(dG .* per_g ./ (1 .+ gd .* s.p.R_access); dims = 1))
        end
    end
    if noise.bandwidth > 0
        I .+= thermal_noise_current(s; bandwidth = noise.bandwidth, temperature = noise.temperature) .*
              randn(rng, s.M)
    end
    if noise.sigma_out > 0
        I .+= noise.sigma_out .* randn(rng, s.M)
    end
    return I
end

"""
    program_conductances(G_target; G_min, G_max, levels = 0, sigma_prog = 0.0,
                         rng = Random.default_rng())

What a tile actually holds after programming `G_target`: clamp to
`[G_min, G_max]`, round to `levels` evenly spaced conductance levels (0 = analog,
no rounding), then multiply by `1 + sigma_prog * randn` (programming error,
independent per cell) and clamp again.
"""
function program_conductances(G_target::AbstractMatrix{<:Real}; G_min::Real, G_max::Real,
                              levels::Integer = 0, sigma_prog::Real = 0.0,
                              rng::AbstractRNG = Random.default_rng())
    0 <= G_min < G_max || throw(ArgumentError("need 0 <= G_min < G_max"))
    levels == 1 && throw(ArgumentError("levels must be 0 (analog) or >= 2"))
    G = clamp.(Float64.(G_target), G_min, G_max)
    if levels >= 2
        step = (G_max - G_min) / (levels - 1)
        G = G_min .+ round.((G .- G_min) ./ step) .* step
    end
    if sigma_prog > 0
        G = clamp.(G .* (1 .+ sigma_prog .* randn(rng, size(G)...)), G_min, G_max)
    end
    return G
end
