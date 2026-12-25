using MemristorODE
using Test
using LinearAlgebra
using Random, Statistics

# The state may pass a bound by solver error inside VTEAM's 1e-6 bound layer.
in_range(x; tol = 1e-5) = all(-tol .<= x .<= 1 + tol)
const WINDOW_CYCLES = parse(Int, get(ENV, "MEMRISTOR_WINDOW_CYCLES", "10000"))

@testset "MemristorODE.jl" begin
     
    @testset "Window Functions" begin
        # Joglekar
        @test window_joglekar(0.5, 0.0, 1.0, 1) == 1.0 - (0.0)^2
        @test window_joglekar(0.0, 0.0, 1.0, 1) == 0.0
        
        # Biolek
        @test window_biolek(0.5, 0.0, 1.0, 1.0, 1) < 1.0
        @test window_biolek(0.0, 0.0, 1.0, 1.0, 1) == 1.0
        @test window_biolek(1.0, 0.0, 1.0, -1.0, 1) == 1.0
    end
 
    @testset "Threshold Model" begin
        p = ThresholdParams()
        @test resistance(0.0, p) == p.R_off
        @test resistance(1.0, p) == p.R_on
        @test current(1.0, 0.5, p) == 1.0 / resistance(0.5, p)
    end
 
    @testset "VTEAM Model" begin
        p = VTEAMParams()
        @test resistance(p.w_on, p) == p.R_on
        @test resistance(p.w_off, p) == p.R_off
        @test conductance(p.w_on, p) == 1.0 / p.R_on

        @testset "sign convention (Kvatinsky 2015)" begin
            @test p.v_on < 0 < p.v_off
            @test p.k_on < 0 < p.k_off
            @test check_vteam_params(p) === p
            @test_throws ArgumentError check_vteam_params(VTEAMParams(v_on = 0.5, v_off = -0.5))
            @test_throws ArgumentError check_vteam_params(VTEAMParams(k_on = 10.0, k_off = -5e-4))
            @test_throws ArgumentError check_vteam_params(VTEAMParams(window = :nosuch))
        end

        @testset "Eq. (3), branch by branch" begin
            w = 1.5e-9   # mid-range, window = :none
            # Expected values worked out by hand from the default parameters:
            # OFF: 5e-4 * (0.5/0.02 - 1)^1 = 5e-4 * 24
            @test vteam_dwdt(0.5, w, p) ≈ 0.012
            # ON: -10 * (-0.5/-0.2 - 1)^3 = -10 * 1.5^3
            @test vteam_dwdt(-0.5, w, p) ≈ -33.75
            # sub-threshold, thresholds included
            for V in (0.0, 0.01, p.v_off, -0.1, p.v_on)
                @test vteam_dwdt(V, w, p) == 0.0
            end
            # positive voltage moves toward w_off (R_off), negative toward w_on (R_on)
            @test vteam_dwdt(1.0, w, p) > 0
            @test vteam_dwdt(-1.0, w, p) < 0
        end

        @testset "state bounds" begin
            @test vteam_dwdt(1.0, p.w_off, p) == 0.0     # not pushed past w_off
            @test vteam_dwdt(-1.0, p.w_on, p) == 0.0     # not pushed past w_on
            @test vteam_dwdt(-1.0, p.w_off, p) < 0       # but can leave w_off
            @test vteam_dwdt(1.0, p.w_on, p) > 0         # and can leave w_on
        end

        @testset "windows" begin
            pk = VTEAMParams(window = :kvatinsky)
            # f_off fades out near w_off, f_on near w_on; each stays open at the other end
            @test vteam_window(pk.w_off, :off, pk) < 0.01
            @test vteam_window(pk.w_on, :off, pk) > 0.5
            @test vteam_window(pk.w_on, :on, pk) < 0.01
            @test vteam_window(pk.w_off, :on, pk) > 0.5
            pj = VTEAMParams(window = :joglekar)
            @test vteam_window(pj.w_on, :on, pj) == 0.0
            @test vteam_window(pj.w_off, :off, pj) == 0.0
            @test vteam_window(p.w_off, :off, p) == 1.0   # :none
            # Biolek: zero at the bound the state moves toward, one at the bound it leaves
            pb = VTEAMParams(window = :biolek)
            @test check_vteam_params(pb) === pb
            @test vteam_window(pb.w_off, :off, pb) == 0.0
            @test vteam_window(pb.w_on, :off, pb) == 1.0
            @test vteam_window(pb.w_on, :on, pb) == 0.0
            @test vteam_window(pb.w_off, :on, pb) == 1.0
            @test 0 < vteam_window(1.5e-9, :off, pb) < 1
        end

        @testset "leaving a bound: Biolek can, Joglekar locks" begin
            # start fully OFF, apply -0.5 V for 1 ns (well past v_on = -0.2 V)
            rb = simulate_vteam(VTEAMParams(window = :biolek, w_init = 3e-9), (0.0, 1e-9), t -> -0.5)
            @test rb.x[end] < 0.5
            # Joglekar is zero at both bounds: the device never comes back. Known property, not a bug.
            rj = simulate_vteam(VTEAMParams(window = :joglekar, w_init = 3e-9), (0.0, 1e-9), t -> -0.5)
            @test state_swing(rj) == 0.0
        end

        @testset "pinched hysteresis (1 V sine, 50 MHz)" begin
            f = 50e6
            T = 1 / f
            ts = range(0, 3T, length = 3001)
            r = simulate_vteam(p, (0.0, 3T), t -> sin(2π * f * t); saveat = ts)
            @test Symbol(r.sol.retcode) === :Success   # test env has no SciMLBase
            # the state stays in range and actually moves
            @test in_range(r.x)
            @test state_swing(r) > 0.01
            # pinched: no current at V = 0
            for k in 1:5
                @test abs(r.I[findfirst(>=(k * T / 2), ts)]) < 1e-12
            end
            # hysteresis: at the same voltage, rising and falling currents differ
            i1 = findfirst(>=(T + T / 8), ts)
            i2 = findfirst(>=(T + 3T / 8), ts)
            @test r.V[i1] ≈ r.V[i2] atol = 1e-3
            @test r.I[i1] > 1.2 * r.I[i2]
        end

        @testset "solver does not stall at a bound" begin
            # With a hard cutoff at the bound, :none and :kvatinsky hit maxiters on this
            # 2-period run: the state reached x = 0 at full speed and the solver chattered.
            f = 50e6
            for w in (:none, :biolek, :kvatinsky)
                r = simulate_vteam(VTEAMParams(window = w), (0.0, 2 / f), t -> sin(2π * f * t))
                @test Symbol(r.sol.retcode) === :Success
                @test r.sol.stats.naccept < 10_000
                @test in_range(r.x)
            end
        end

        @testset "silent no-op writes are caught" begin
            L = p.w_off - p.w_on
            rate = p.k_off * (1 / p.v_off - 1) / L     # dx/dt at 1 V, window :none

            # a real write: 1 V for 10 ns moves x by rate * 10 ns
            r = simulate_vteam(p, (0.0, 10e-9), t -> 1.0)
            @test assert_state_moved(r) ≈ rate * 10e-9 rtol = 1e-6

            # below threshold: nothing moves at all
            r = simulate_vteam(p, (0.0, 1e-6), t -> 0.01)
            @test state_swing(r) == 0.0
            @test_throws ErrorException assert_state_moved(r)

            # too short: 1 V for 10 ps moves x by only 8e-5
            r = simulate_vteam(p, (0.0, 10e-12), t -> 1.0)
            @test state_swing(r) ≈ rate * 10e-12 rtol = 1e-6
            @test_throws ErrorException assert_state_moved(r)

            # a 1 ns pulse inside a 100 ns run. With no step limit the adaptive solver
            # steps over it (dx/dt = 0 everywhere else) and the write silently does nothing.
            # (Depends on the solver's step choice; if an upgrade changes it, drop these two lines.)
            pulse(t) = 50e-9 <= t < 51e-9 ? 1.0 : 0.0
            r = simulate_vteam(p, (0.0, 100e-9), pulse; dtmax = Inf)
            @test_throws ErrorException assert_state_moved(r)
            # the default dtmax (run / 1000 = 0.1 ns) sees it, and tstops land on its edges
            r = simulate_vteam(p, (0.0, 100e-9), pulse)
            @test assert_state_moved(r) ≈ rate * 1e-9 rtol = 1e-3
            r = simulate_vteam(p, (0.0, 100e-9), pulse; tstops = [50e-9, 51e-9])
            @test assert_state_moved(r) ≈ rate * 1e-9 rtol = 1e-4
        end

        @testset "too fast: swing falls as 1/f" begin
            # With these parameters every negative half-cycle resets x to 0, so in steady
            # state the swing is the rise during one positive half-cycle (window :none):
            #   dx = k_off/(L 2 pi f) * (2 cos(th0)/v_off - pi + 2 th0),  th0 = asin(v_off)
            L = p.w_off - p.w_on
            th0 = asin(p.v_off)
            swing_exact(f) = p.k_off / (L * 2π * f) * (2cos(th0) / p.v_off - π + 2th0)
            for f in (5e6, 5e7, 5e8, 5e9)
                r = simulate_vteam(p, (0.0, 3 / f), t -> sin(2π * f * t);
                                   saveat = range(2 / f, 3 / f, length = 2001))   # last period only
                @test Symbol(r.sol.retcode) === :Success
                @test assert_state_moved(r; min_dx = 1e-4) ≈ swing_exact(f) rtol = 1e-5
            end
            # at 50 GHz the device is a fixed resistor: the write check fires
            f = 5e10
            r = simulate_vteam(p, (0.0, 3 / f), t -> sin(2π * f * t);
                               saveat = range(2 / f, 3 / f, length = 2001))
            @test state_swing(r) < 1e-3
            @test_throws ErrorException assert_state_moved(r)
        end
    end
 
    @testset "0.3 window test: $(WINDOW_CYCLES) cycles" begin
        # 1 V sine at 1 MHz: each half-cycle drives the :none state all the way to the
        # bound, so every cycle hits both bounds. Track the state over every solver step,
        # and compare the swing of the last cycle with cycle 10 (no drift, no collapse).
        f = 1e6
        T = 1 / f
        run(w, n; kw...) = simulate_vteam(VTEAMParams(window = w), (0.0, n * T), t -> sin(2π * f * t);
                                              saveat = range((n - 1) * T, n * T, length = 2001),
                                              dtmax = T / 50, maxiters = 10^8, kw...)
        for w in (:none, :biolek, :kvatinsky)
            @testset "$w" begin
                ext, cb = state_extrema_tracker()
                r = run(w, WINDOW_CYCLES, callback = cb)
                @test Symbol(r.sol.retcode) === :Success
                @test in_range(ext)
                @test state_swing(r) > 0.5
                @test state_swing(r) ≈ state_swing(run(w, 10)) rtol = 1e-5
            end
        end
        @testset "joglekar locks (terminal state problem)" begin
            # Zero at both bounds: once the state reaches a bound it (nearly) never leaves.
            # Cycle 1 swings the full range, then the swing collapses to ~0.003 and stays
            # there: the device sits at R_on and stops switching. Known property of the
            # window, not a solver bug. (The residual 0.003 is set by how close the solver
            # gets to the bound, ~3e-12; an exact 0 would lock completely.)
            ext, cb = state_extrema_tracker()
            r = run(:joglekar, WINDOW_CYCLES, callback = cb)
            @test Symbol(r.sol.retcode) === :Success
            @test in_range(ext)
            @test state_swing(run(:joglekar, 1)) > 0.99
            @test state_swing(r) < 0.01
        end
        @testset "threshold model (Biolek), raw state" begin
            # 1 kHz so its half-cycles saturate too. Read the raw solver state:
            # simulate_memristor clamps w afterwards, which would hide an excursion.
            ft = 1e3
            Tt = 1 / ft
            runt(n; kw...) = simulate_memristor(ThresholdParams(), (0.0, n * Tt), t -> sin(2π * ft * t);
                                                saveat = range((n - 1) * Tt, n * Tt, length = 2001),
                                                dtmax = Tt / 50, maxiters = 10^8, kw...)
            raw(r) = [u[1] for u in r.sol.u]
            ext, cb = state_extrema_tracker()
            r = runt(WINDOW_CYCLES, callback = cb)
            @test Symbol(r.sol.retcode) === :Success
            @test 0 <= ext[1] && ext[2] <= 1
            @test state_swing(raw(r)) > 0.5
            @test state_swing(raw(r)) ≈ state_swing(raw(runt(10))) rtol = 1e-3
        end
    end

    @testset "Signals" begin
        @test sinusoidal_wave(0.0) == 0.0
        @test triangular_wave(0.0) == 0.0
        @test pulse_train(0.0) == -1.0 # Default V_low

        @testset "pulse_train starts low, like SPICE PULSE" begin
            # low 1 us -> high 1 us, period 2 us
            @test pulse_train(0.0) == -1.0
            @test pulse_train(0.5e-6) == -1.0
            @test pulse_train(1.5e-6) == 1.0
            @test pulse_train(2.5e-6) == -1.0                      # periodic
            # with a rise time it still starts low, and the ramps are linear
            kw = (t_low = 1e-6, t_rise = 0.2e-6, t_high = 1e-6)    # period 2.4 us
            @test pulse_train(0.0; kw...) == -1.0
            @test pulse_train(1.1e-6; kw...) ≈ 0.0 atol = 1e-12               # halfway up
            @test pulse_train(1.5e-6; kw...) == 1.0
            @test pulse_train(2.3e-6; kw...) ≈ 0.0 atol = 1e-12               # halfway down
            @test pulse_train(2.4e-6; kw...) == -1.0               # next period
            @test pulse_train_edges(2.4e-6; kw...) ≈ [1.0, 1.2, 2.2, 2.4] .* 1e-6
            @test pulse_train_edges(4e-6) ≈ [1, 2, 3, 4] .* 1e-6
        end

        @testset "pulse_train write, with edges as tstops" begin
            # one 1 V, 10 ns pulse after 1 us low: moves x by the analytic amount
            p = VTEAMParams()
            kw = (V_high = 1.0, V_low = 0.0, t_low = 1e-6, t_high = 10e-9)
            r = simulate_vteam(p, (0.0, 1.5e-6), t -> pulse_train(t; kw...);
                               tstops = pulse_train_edges(1.5e-6; t_low = 1e-6, t_high = 10e-9))
            rate = p.k_off * (1 / p.v_off - 1) / (p.w_off - p.w_on)
            @test assert_state_moved(r) ≈ rate * 10e-9 rtol = 1e-4
        end
    end
 
    @testset "1T1R tile solver" begin
        G = [10e-6 50e-6 100e-6; 20e-6 80e-6 5e-6; 60e-6 1e-6 40e-6; 30e-6 70e-6 90e-6]   # 4 x 3
        V = [0.2, 0.1, 0.15, 0.05]

        @testset "ideal wires" begin
            s = CrossbarSolver(G, TileParams(r_row = 0, r_col = 0))
            @test crossbar_solve(s, V).I ≈ G' * V rtol = 1e-12
            # 1T1R: each cell is the RRAM in series with the access transistor
            Ra = 2e3
            s = CrossbarSolver(G, TileParams(r_row = 0, r_col = 0, R_access = Ra))
            r = crossbar_solve(s, V)
            @test r.I ≈ (G ./ (1 .+ G .* Ra))' * V rtol = 1e-12
            @test r.V_cell ≈ V ./ (1 .+ G .* Ra) rtol = 1e-12     # voltage division
        end

        @testset "hand-computed wire cases" begin
            g1, g2, rw, v = 50e-6, 80e-6, 10.0, 0.2
            # one row, two cells: the far cell sees V * gw / (gw + g2)
            r = crossbar_solve(CrossbarSolver([g1 g2], TileParams(r_row = rw, r_col = rw)), [v])
            @test r.I ≈ [g1 * v, g2 * v * (1 / rw) / (1 / rw + g2)] rtol = 1e-12
            # one column, two rows: the top cell's current crosses one column segment
            r = crossbar_solve(CrossbarSolver(reshape([g1, g2], 2, 1), TileParams(r_row = rw, r_col = rw)), [v, v / 2])
            vc = g1 * v / (g1 + 1 / rw)
            @test r.I ≈ [vc / rw + g2 * v / 2] rtol = 1e-12
        end

        @testset "Kirchhoff and IR drop" begin
            for Ra in (0.0, 2e3)
                s = CrossbarSolver(G, TileParams(r_row = 5.0, r_col = 5.0, R_access = Ra))
                r = crossbar_solve(s, V)
                @test sum(r.I) ≈ sum(r.I_in) rtol = 1e-10            # current is conserved
                @test sum(r.I_cell; dims = 1)[:] ≈ r.I rtol = 1e-10   # columns collect their cells
                ideal = crossbar_solve(CrossbarSolver(G, TileParams(r_row = 0, r_col = 0, R_access = Ra)), V).I
                @test all(r.I .< ideal)                              # IR drop only lowers currents
            end
        end

        @testset "batched inputs match single reads" begin
            s = CrossbarSolver(G, TileParams(r_row = 2.0, r_col = 3.0, R_access = 1e3))
            Vs = [V V ./ 2 reverse(V)]
            Ib = crossbar_solve(s, Vs).I
            for k in 1:3
                @test Ib[:, k] ≈ crossbar_solve(s, Vs[:, k]).I rtol = 1e-12
            end
        end

        @testset "nonlinear cells (sinh)" begin
            # V0 -> Inf recovers the linear tile
            p_lin = TileParams(r_row = 2.0, r_col = 2.0, R_access = 1e3)
            p_nl = TileParams(r_row = 2.0, r_col = 2.0, R_access = 1e3, V0 = 1e4)
            @test crossbar_solve(CrossbarSolver(G, p_nl), V).I ≈ crossbar_solve(CrossbarSolver(G, p_lin), V).I rtol = 1e-6
            # ideal wires, no access transistor: I = sum_i G V0 sinh(V_i / V0)
            V0 = 0.25
            r = crossbar_solve(CrossbarSolver(G, TileParams(r_row = 0, r_col = 0, V0 = V0)), V)
            @test r.I ≈ (G' * (V0 .* sinh.(V ./ V0))) rtol = 1e-12
            # with wires and access transistor: still conserves current, and sinh > linear
            s = CrossbarSolver(G, TileParams(r_row = 2.0, r_col = 2.0, R_access = 1e3, V0 = V0))
            r = crossbar_solve(s, V)
            @test sum(r.I) ≈ sum(r.I_in) rtol = 1e-10
            @test all(r.I .> crossbar_solve(CrossbarSolver(G, p_lin), V).I)
            @test_throws ArgumentError crossbar_solve(s, [V V])
        end

        @testset "noise sources" begin
            s = CrossbarSolver(G, TileParams(r_row = 1.0, r_col = 1.0, R_access = 1e3))
            I0 = crossbar_solve(s, V).I
            @test crossbar_read(s, V) == I0                                     # no noise: deterministic
            nz = NoiseParams(sigma_read = 0.02, sigma_out = 1e-8)
            @test crossbar_read(s, V; noise = nz, rng = MersenneTwister(1)) ==
                  crossbar_read(s, V; noise = nz, rng = MersenneTwister(1))     # seeded: reproducible
            rng = MersenneTwister(2)
            # output noise alone: zero mean, std sigma_out
            Is = reduce(hcat, (crossbar_read(s, V; noise = NoiseParams(sigma_out = 1e-7), rng) for _ in 1:20_000))
            @test mean(Is .- I0) ≈ 0 atol = 5e-9
            @test std(Is .- I0) ≈ 1e-7 rtol = 0.02
            # read noise: first order and exact agree in distribution at small sigma
            nf = NoiseParams(sigma_read = 0.01, read_noise = :first_order)
            ne = NoiseParams(sigma_read = 0.01, read_noise = :exact)
            sf = std(reduce(hcat, (crossbar_read(s, V; noise = nf, rng) .- I0 for _ in 1:4000)); dims = 2)
            se = std(reduce(hcat, (crossbar_read(s, V; noise = ne, rng) .- I0 for _ in 1:4000)); dims = 2)
            @test sf ≈ se rtol = 0.08
            # and match the analytic std with ideal wires: sigma * sqrt(sum_i (G V_cell / (1 + G Ra))^2)
            sid = CrossbarSolver(G, TileParams(r_row = 0, r_col = 0, R_access = 1e3))
            ri = crossbar_solve(sid, V)
            expected = 0.01 .* sqrt.(vec(sum((G .* ri.V_cell ./ (1 .+ G .* 1e3)) .^ 2; dims = 1)))
            sa = std(reduce(hcat, (crossbar_read(sid, V; noise = nf, rng) .- ri.I for _ in 1:20_000)); dims = 2)
            @test vec(sa) ≈ expected rtol = 0.03
            # thermal noise: 4kT Δf sum_i g
            g = G ./ (1 .+ G .* 1e3)
            @test thermal_noise_current(s; bandwidth = 1e8) ≈ sqrt.(4 * 1.380649e-23 * 300 * 1e8 .* vec(sum(g; dims = 1)))
            @test_throws ArgumentError crossbar_read(s, V; noise = NoiseParams(read_noise = :nope))
        end

        @testset "read disturb vs threshold" begin
            V_read, t_read = 0.2, 10e-9
            n = 1e6                                    # one million reads, back to back
            # threshold above V_read: the state never moves, however many reads
            for th in (0.21, 0.25, 0.5)
                r = simulate_vteam(VTEAMParams(v_off = th), (0.0, n * t_read), t -> V_read)
                @test state_swing(r) == 0.0
                r = simulate_vteam(VTEAMParams(v_on = -th), (0.0, n * t_read), t -> -V_read)
                @test state_swing(r) == 0.0
            end
            # at exactly the threshold: still sub-threshold (Eq. 3 is strict)
            @test state_swing(simulate_vteam(VTEAMParams(v_off = V_read), (0.0, n * t_read), t -> V_read)) == 0.0
            # 1 % below: drifts at the Eq. (3) rate, k_off (V/v_off - 1) / L per second
            p = VTEAMParams(v_off = 0.99 * V_read)
            r = simulate_vteam(p, (0.0, 1e3 * t_read), t -> V_read)
            @test state_swing(r) ≈ p.k_off * (1 / 0.99 - 1) / (p.w_off - p.w_on) * 1e3 * t_read rtol = 1e-6
            # in a 1T1R tile every RRAM sees less than V_read
            s = CrossbarSolver(G, TileParams(r_row = 1.0, r_col = 1.0, R_access = 2e3))
            @test maximum(crossbar_solve(s, fill(V_read, 4)).V_cell) < V_read / (1 + minimum(G) * 2e3) + 1e-12
        end

        @testset "program_conductances" begin
            Gt = [0.5e-6 33e-6; 67e-6 120e-6]
            Gp = program_conductances(Gt; G_min = 1e-6, G_max = 100e-6, levels = 4)
            @test Gp ≈ [1e-6 34e-6; 67e-6 100e-6] rtol = 1e-12      # clamp, then the nearest of 4 levels
            Gn = program_conductances(fill(50e-6, 200, 200); G_min = 1e-6, G_max = 100e-6, sigma_prog = 0.05,
                                      rng = MersenneTwister(3))
            @test std(Gn) / mean(Gn) ≈ 0.05 rtol = 0.05
            @test all(1e-6 .<= Gn .<= 100e-6)
        end
    end

    @testset "Crossbar Array" begin
        rows, cols = 4, 4
        xbar = CrossbarArray(rows, cols, R_wire=0.0)
         
        V_in = ones(rows)
        I_ideal = ideal_mvm(xbar.conductances, V_in)
        I_sim = simulate_crossbar_mvm(xbar, V_in, apply_noise=false)
         
        @test I_ideal ≈ I_sim
         
        # Test MNA matrix building
        A = build_crossbar_mna_matrix(rows, cols, xbar.conductances, 1.0)
        @test size(A) == (2*rows*cols, 2*rows*cols)
    end
 
end