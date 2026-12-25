"""
    VTEAMParams

Parameters of the VTEAM (Voltage ThrEshold Adaptive Memristor) model,
S. Kvatinsky, M. Ramadan, E. G. Friedman, A. Kolodny, "VTEAM: A General Model
for Voltage-Controlled Memristors", IEEE TCAS-II 62(8), 2015.

Sign convention (as in the paper, and in `XyceSim/models/memristor.va`):
`v_on < 0 < v_off` and `k_on < 0 < k_off`. A voltage above `v_off` drives the
state toward `w_off` (insulating, `R_off`); a voltage below `v_on` drives it
toward `w_on` (conducting, `R_on`).

Units are SI: volts, metres, metres per second, ohms.

Default values: the VTEAM column of the "suggested parameters" table in
*Manual for Using Memristor Models*, Technion EE dept. (D. Fliter,
K. Talisveyberg, ed. M. Ramadan, 2014),
https://asic2.group/wp-content/uploads/2017/09/Manual.pdf. That table was made
for a demonstration drive (1 V sine at 50 MHz), not fitted to a specific
device; replace it with a cited device fit for Stage 1.

Fields:
- `v_on`, `v_off`: threshold voltages (V)
- `k_on`, `k_off`: rate coefficients (m/s)
- `alpha_on`, `alpha_off`: nonlinearity exponents
- `w_on`, `w_off`: state bounds (m); `w_off - w_on` is the device width D
- `R_on`, `R_off`: resistance at `w_on` and `w_off` (Ω)
- `w_init`: initial state (m)
- `window`: `:none` (default), `:joglekar`, `:biolek` or `:kvatinsky` (see [`vteam_window`](@ref))
- `p_window`: exponent p of the Joglekar and Biolek windows
- `a_on`, `a_off`, `w_c`: Kvatinsky window parameters (m), set for D = 3 nm
"""
Base.@kwdef struct VTEAMParams
    v_on::Float64 = -0.2
    v_off::Float64 = 0.02
    k_on::Float64 = -10.0
    k_off::Float64 = 5e-4
    alpha_on::Float64 = 3.0
    alpha_off::Float64 = 1.0
    w_on::Float64 = 0.0
    w_off::Float64 = 3e-9
    R_on::Float64 = 50.0
    R_off::Float64 = 1000.0
    w_init::Float64 = 1.5e-9
    window::Symbol = :none
    p_window::Int = 2
    a_on::Float64 = 2e-9
    a_off::Float64 = 1.2e-9
    w_c::Float64 = 1.07e-9
end

"""
Solver tolerances for [`simulate_vteam`](@ref). They apply to the normalized
state `x = (w - w_on) / (w_off - w_on)`, which lies in [0, 1], so `abstol` is
a fraction of the full state range. Hysteresis loops change shape with loose
tolerances: change these here, once, rather than per call.
"""
const VTEAM_RELTOL = 1e-8
const VTEAM_ABSTOL = 1e-10

"""
Width of the layer next to each bound, as a fraction of the state range, in
which [`vteam_dwdt`](@ref) ramps a change toward that bound down to zero.
1e-6 of a 3 nm device is 3 fm: physically nothing, numerically it keeps the
right-hand side continuous.
"""
const VTEAM_BOUND_LAYER = 1e-6

"Window functions accepted by [`VTEAMParams`](@ref)."
const VTEAM_WINDOWS = (:none, :joglekar, :biolek, :kvatinsky)

"""
    check_vteam_params(p::VTEAMParams)

Throw an `ArgumentError` if `p` breaks the VTEAM sign convention or has an
empty state range.
"""
function check_vteam_params(p::VTEAMParams)
    p.v_on < 0 < p.v_off ||
        throw(ArgumentError("VTEAM needs v_on < 0 < v_off, got v_on = $(p.v_on), v_off = $(p.v_off)"))
    p.k_on < 0 < p.k_off ||
        throw(ArgumentError("VTEAM needs k_on < 0 < k_off, got k_on = $(p.k_on), k_off = $(p.k_off)"))
    p.w_on < p.w_off ||
        throw(ArgumentError("VTEAM needs w_on < w_off, got w_on = $(p.w_on), w_off = $(p.w_off)"))
    p.w_on <= p.w_init <= p.w_off ||
        throw(ArgumentError("w_init = $(p.w_init) is outside [w_on, w_off]"))
    p.window in VTEAM_WINDOWS ||
        throw(ArgumentError("unknown window $(repr(p.window)); use one of $(VTEAM_WINDOWS)"))
    return p
end

"""
    resistance(w, p::VTEAMParams)

Linear I-V relation (paper Eq. 4): R(w) = R_on + (w - w_on)/(w_off - w_on) * (R_off - R_on).
"""
function resistance(w::Real, p::VTEAMParams)
    w_clamped = clamp(w, p.w_on, p.w_off)
    w_norm = (w_clamped - p.w_on) / (p.w_off - p.w_on)
    return p.R_on + w_norm * (p.R_off - p.R_on)
end

"""
    conductance(w, p::VTEAMParams)

Conductance 1/R(w) of the VTEAM device at state `w`.
"""
function conductance(w::Real, p::VTEAMParams)
    return 1.0 / resistance(w, p)
end

"""
    vteam_window(w, direction, p::VTEAMParams)

Window function for a change of state in `direction` (`:off` when w grows,
`:on` when it shrinks), evaluated at `w` clamped to [w_on, w_off].

- `:none`: 1. The state is stopped at its bounds by [`vteam_dwdt`](@ref).
  This is `window_type = 0` in `memristor.va`.
- `:joglekar`: the same Joglekar window in both directions. It is zero at both
  bounds, so a state that reaches a bound can never leave it.
  This is `window_type = 1` in `memristor.va`.
- `:biolek`: Biolek window, f = 1 - (x - stp(-dx))^(2p) with x normalized to
  [0, 1]. It is zero at the bound the state moves toward and one at the bound
  it leaves, so unlike Joglekar it does not lock at a bound.
  This is `window_type = 2` in `memristor.va` (which keys on the sign of the
  current; with the linear I-V relation that is the sign of dw).
- `:kvatinsky`: the direction-dependent window of the paper,
  f_off(w) = exp(-exp((w - a_off)/w_c)) and f_on(w) = exp(-exp(-(w - a_on)/w_c)).
  This is `window_type = 5` in `memristor.va`.
"""
function vteam_window(w::Real, direction::Symbol, p::VTEAMParams)
    wc = clamp(w, p.w_on, p.w_off)
    if p.window === :none
        return one(wc)
    elseif p.window === :joglekar
        return window_joglekar(wc, p.w_on, p.w_off, p.p_window)
    elseif p.window === :biolek
        return window_biolek(wc, p.w_on, p.w_off, direction === :off ? 1.0 : -1.0, p.p_window)
    elseif p.window === :kvatinsky
        if direction === :off
            return exp(-exp((wc - p.a_off) / p.w_c))
        else
            return exp(-exp(-(wc - p.a_on) / p.w_c))
        end
    end
    throw(ArgumentError("unknown window $(repr(p.window))"))
end

"""
    vteam_dwdt(V, w, p::VTEAMParams)

State derivative dw/dt (m/s) at voltage `V` and state `w`, paper Eq. (3):

    dw/dt = k_off (V/v_off - 1)^alpha_off f_off(w)   if V > v_off > 0
          = 0                                        if v_on <= V <= v_off
          = k_on  (V/v_on  - 1)^alpha_on  f_on(w)    if V < v_on < 0

Within [`VTEAM_BOUND_LAYER`](@ref) of a bound (as a fraction of the state
range), a change toward that bound is scaled linearly down to zero at the
bound, so the state never passes it. A plain cutoff (dw = 0 exactly at the
bound) makes the right-hand side discontinuous; the solver then chatters at the
bound and stalls (seen at cycle ~3900 of a 1 MHz sine, and earlier at 50 MHz).
"""
function vteam_dwdt(V::Real, w::Real, p::VTEAMParams)
    T = promote_type(typeof(V), typeof(w), Float64)
    if V > p.v_off
        dw = T(p.k_off * (V / p.v_off - 1)^p.alpha_off * vteam_window(w, :off, p))
    elseif V < p.v_on
        dw = T(p.k_on * (V / p.v_on - 1)^p.alpha_on * vteam_window(w, :on, p))
    else
        return zero(T)
    end
    delta = VTEAM_BOUND_LAYER * (p.w_off - p.w_on)
    if dw > 0
        return dw * clamp((p.w_off - w) / delta, 0, 1)
    else
        return dw * clamp((w - p.w_on) / delta, 0, 1)
    end
end

"""
    vteam_dynamics!(dx, x, params, t; voltage_func)

ODE right-hand side for the normalized state `x = (w - w_on)/(w_off - w_on)`.
Integrating `x` in [0, 1] rather than `w` in metres keeps the solver's
absolute tolerance meaningful; `memristor.va` does the same.
"""
function vteam_dynamics!(dx, x, params::VTEAMParams, t; voltage_func)
    p = params
    L = p.w_off - p.w_on
    w = p.w_on + x[1] * L
    dx[1] = vteam_dwdt(voltage_func(t), w, p) / L
    return nothing
end

"""
    simulate_vteam(params::VTEAMParams, tspan, voltage_func; kwargs...)

Simulate one VTEAM device driven by `voltage_func(t)`. Returns a named tuple
with the solution `sol`, times `t`, state `w` (m), normalized state `x`,
voltage `V`, current `I` and resistance `R`.

Keyword arguments: `solver` (default `Rodas5P()`), `reltol` and `abstol`
(default [`VTEAM_RELTOL`](@ref) and `VTEAM_ABSTOL`, on `x`), `saveat`
(default 1000 points over `tspan`), `dtmax` (default `tspan` length / 1000).
Any other keyword goes to `solve`.

Skipped drive: wherever dx/dt = 0 (below threshold, or the state parked at a
bound) the adaptive solver cannot see the drive coming and lengthens its
steps. Without `dtmax` it can step over a pulse, or over a whole half-cycle of
a sine (seen at 50 and 500 MHz), and the write silently does nothing. The
default `dtmax` guards against drive features longer than 1/1000 of the run;
for shorter pulses pass their edges as `tstops = [t_start, t_end]`, and for
long runs (many cycles) pass a `dtmax` of a small fraction of the period.
Check every write with [`assert_state_moved`](@ref).
"""
function simulate_vteam(params::VTEAMParams, tspan::Tuple, voltage_func;
                        solver=Rodas5P(), abstol=VTEAM_ABSTOL, reltol=VTEAM_RELTOL,
                        saveat=nothing, dtmax=(tspan[2] - tspan[1]) / 1000, kwargs...)
    p = check_vteam_params(params)
    L = p.w_off - p.w_on
    x0 = [(p.w_init - p.w_on) / L]

    ode_func!(dx, x, prm, t) = vteam_dynamics!(dx, x, prm, t; voltage_func=voltage_func)

    prob = ODEProblem(ode_func!, x0, tspan, p)

    if saveat === nothing
        saveat = range(tspan[1], tspan[2], length=1000)
    end

    sol = solve(prob, solver; abstol=abstol, reltol=reltol, saveat=saveat, dtmax=dtmax, kwargs...)

    t = sol.t
    x = [s[1] for s in sol.u]
    w = p.w_on .+ x .* L
    V = voltage_func.(t)
    R = resistance.(w, Ref(p))
    I = V ./ R

    return (sol=sol, t=t, w=w, x=x, V=V, I=I, R=R)
end

"""
    state_swing(r)

Range `maximum - minimum` of the normalized state over a simulation result:
`r.x` for [`simulate_vteam`](@ref), `r.w` (already in [0, 1]) for
[`simulate_memristor`](@ref). Uses the saved points only.
"""
state_swing(r) = state_swing(hasproperty(r, :x) ? r.x : r.w)
state_swing(x::AbstractVector{<:Real}) = maximum(x) - minimum(x)

"""
    assert_state_moved(r; min_dx = 1e-3)

Return [`state_swing`](@ref)`(r)` if the state moved by at least `min_dx`
(a fraction of the full state range), and throw otherwise.

A write that does not move the state is a silent failure: the simulation
succeeds, the device just stays a resistor at its initial value. This happens
when the drive is below threshold, too short or too fast (the change per
half-cycle scales as 1/f), or when the solver stepped over a short pulse.
Call this after every simulated write.
"""
function assert_state_moved(r; min_dx::Real = 1e-3)
    dx = state_swing(r)
    dx >= min_dx || error("write did not move the state: swing = $(dx) < min_dx = $(min_dx). " *
                          "The drive is below threshold, too short or too fast, or the solver " *
                          "stepped over the pulse (pass its edges as tstops); the result is the " *
                          "initial resistance.")
    return dx
end

"""
    ext, cb = state_extrema_tracker()

A callback that records the minimum and maximum of the state over every
accepted solver step into `ext = [min, max]`. Pass `callback = cb` to
[`simulate_vteam`](@ref) or [`simulate_memristor`](@ref). Use it for long runs
(e.g. 10^4 cycles), where saving every step would need gigabytes and `saveat`
points can miss a short excursion between them.
"""
function state_extrema_tracker()
    ext = [Inf, -Inf]
    function track!(integ)
        ext[1] = min(ext[1], integ.u[1])
        ext[2] = max(ext[2], integ.u[1])
        u_modified!(integ, false)
    end
    cb = DiscreteCallback((u, t, integ) -> true, track!; save_positions = (false, false))
    return ext, cb
end
