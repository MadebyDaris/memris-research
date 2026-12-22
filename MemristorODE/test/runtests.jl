using MemristorODE
using Test
using LinearAlgebra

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
        end

        @testset "pinched hysteresis (1 V sine, 50 MHz)" begin
            f = 50e6
            T = 1 / f
            ts = range(0, 3T, length = 3001)
            r = simulate_vteam(p, (0.0, 3T), t -> sin(2π * f * t); saveat = ts)
            @test Symbol(r.sol.retcode) === :Success   # test env has no SciMLBase
            # the state stays in range (up to solver tolerance) and actually moves
            @test all(-1e-6 .<= r.x .<= 1 + 1e-6)
            @test maximum(r.x) - minimum(r.x) > 0.01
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
    end
 
    @testset "Signals" begin
        @test sinusoidal_wave(0.0) == 0.0
        @test triangular_wave(0.0) == 0.0
        @test pulse_train(0.0) == -1.0 # Default V_low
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