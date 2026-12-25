"""
    triangular_wave(t; amplitude, period)

Generate triangular wave voltage signal.
"""
function triangular_wave(t; amplitude=1.0, period=1e-3)
    phase = mod(t, period) / period
    if phase < 0.25
        return 4 * amplitude * phase
    elseif phase < 0.75
        return amplitude * (2 - 4 * phase)
    else
        return 4 * amplitude * (phase - 1)
    end
end

"""
    sinusoidal_wave(t; amplitude, frequency)

Generate sinusoidal voltage signal.
"""
function sinusoidal_wave(t; amplitude=1.0, frequency=1e3)
    return amplitude * sin(2π * frequency * t)
end

"""
    pulse_train(t; V_high=1.0, V_low=-1.0, t_high=1e-6, t_low=1e-6, t_rise=0.0)

Periodic pulse train for SET/RESET programming. Each period is

    low (t_low) -> rise (t_rise) -> high (t_high) -> fall (t_rise)

so the train starts at `V_low` at t = 0, whatever `t_rise` is. Same waveform as
the SPICE source

    PULSE(V_low V_high TD=t_low TR=t_rise TF=t_rise PW=t_high PER=t_low+t_high+2*t_rise)

so a MemristorODE drive and a Xyce netlist can use the same numbers.
The edges are discontinuities (or kinks) in the drive: pass
[`pulse_train_edges`](@ref) as `tstops` so the solver cannot step over a pulse.
"""
function pulse_train(t; V_high=1.0, V_low=-1.0, t_high=1e-6, t_low=1e-6, t_rise=0.0)
    T = t_low + t_rise + t_high + t_rise
    phase = mod(t, T)

    if phase < t_low
        return V_low
    elseif phase < t_low + t_rise
        return V_low + (V_high - V_low) * ((phase - t_low) / t_rise)
    elseif phase < t_low + t_rise + t_high
        return V_high
    else
        return V_high + (V_low - V_high) * ((phase - t_low - t_rise - t_high) / t_rise)
    end
end

"""
    pulse_train_edges(t_end; t_high=1e-6, t_low=1e-6, t_rise=0.0)

Times in [0, t_end] where [`pulse_train`](@ref) with the same timing changes
slope: the start and end of every rise and fall. Pass them as `tstops` to
`simulate_vteam` / `simulate_memristor`.
"""
function pulse_train_edges(t_end; t_high=1e-6, t_low=1e-6, t_rise=0.0)
    T = t_low + t_rise + t_high + t_rise
    offsets = unique([t_low, t_low + t_rise, t_low + t_rise + t_high, T])
    edges = Float64[]
    k = 0
    while k * T <= t_end
        for o in offsets
            e = k * T + o
            e <= t_end && push!(edges, e)
        end
        k += 1
    end
    return edges
end
