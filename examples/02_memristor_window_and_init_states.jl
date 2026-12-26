# 02 - Window functions (Joglekar, Biolek, Linear) & initial resistance sweep.
#
# Run: julia --project=scripts examples/02_memristor_window_and_init_states.jl
#
# Compares nonlinear dopant-drift window models inside Xyce (via Jyce SubcircuitCall)
# and sweeps the initial resistance Rinit across the [Ron, Roff] range using `sweep`.

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("02: Window functions & initial state sweep (Jyce)...")

# Panel A: Analytical window functions f(x)
xs = range(0.0, 1.0, length = 301)
p_win = plot(xlabel = "Normalized state x = w/D", ylabel = "Window f(x)",
             title = "Dopant-Drift Window Functions", legend = :bottom, ylims = (-0.03, 1.08))
plot!(p_win, xs, 1 .- (2 .* xs .- 1) .^ 2;  color = PALETTE[1], label = "Joglekar (p=1)")
plot!(p_win, xs, 1 .- (2 .* xs .- 1) .^ 4;  color = PALETTE[2], label = "Joglekar (p=2)")
plot!(p_win, xs, 1 .- (2 .* xs .- 1) .^ 8;  color = PALETTE[3], label = "Joglekar (p=4)")
plot!(p_win, xs, 1 .- (xs .- 1.0) .^ 2;     color = PALETTE[4], linestyle = :dash, label = "Biolek (p=1, i<0)")
plot!(p_win, xs, 1 .- (xs .- 0.0) .^ 2;     color = PALETTE[5], linestyle = :dot,  label = "Biolek (p=1, i>0)")

# Panel B: Compare Xyce I-V loops across window models
sim = Simulator()
models = [
    ("Joglekar p=1", :mem_joglekar, (p = 1,)),
    ("Joglekar p=2", :mem_joglekar, (p = 2,)),
    ("Joglekar p=4", :mem_joglekar, (p = 4,)),
    ("Biolek p=1",   :mem_biolek,   (p = 1,)),
    ("Biolek p=2",   :mem_biolek,   (p = 2,)),
    ("Linear (hard)", :mem_linear,  NamedTuple()),
]

p_iv = plot(xlabel = "Voltage V (V)", ylabel = "Current I (mA)",
            title = "I–V Loops by Window Model (1 Hz, 1.3 V)", legend = :topleft)
p_st = plot(xlabel = "Time (s)", ylabel = "State x = w/D",
            title = "State Evolution by Window Model", legend = :topright, ylims = (-0.02, 1.05))

for (k, (lbl, sub, extra)) in enumerate(models)
    ckt = Circuit(
        RawCard(MEMRISTOR_SUBCKT_BIOLEK_3T),
        VoltageSource(:V1, :in, :gnd, Sine(0.0, 1.3, 1.0)),
        SubcircuitCall(:XM1, (:in, :gnd, :xstate), sub;
                       Ron = 100, Roff = 16e3, Rinit = 11e3, extra...);
        title = "Window test: $lbl",
    )
    res = simulate(ckt, Transient(2e-3, 2.0; uic = true);
                   outputs = [:in, :xstate, branch_current(:V1)], sim = sim)
    col = PALETTE[mod1(k, length(PALETTE))]
    t = times(res)
    v = res["V(IN)"]
    i = -res["I(V1)"]
    x = res["V(XSTATE)"]
    plot!(p_iv, v, i .* 1e3; color = col, label = lbl)
    plot!(p_st, t[2:end], x[2:end]; color = col, label = lbl)
end

# Panel D: Sweep initial resistance Rinit using Jyce `sweep`
rinits = [1e3, 4e3, 8e3, 12e3, 15e3]
ckt_init = Circuit(
    RawCard(MEMRISTOR_SUBCKT_BIOLEK_3T),
    VoltageSource(:V1, :in, :gnd, Sine(0.0, 1.1, 1.5)),
    SubcircuitCall(:XM1, (:in, :gnd, :xstate), :mem_biolek;
                   Ron = 100, Roff = 16e3, Rinit = :rinit, p = 2);
    title = "Biolek Rinit sweep",
)
param!(ckt_init, :rinit => 8e3)
sw = sweep(ckt_init, Transient(1e-3, 2.0 / 1.5; uic = true), :rinit => rinits;
           outputs = [:in, :xstate, branch_current(:V1)], sim = sim)

p_rinit = plot(xlabel = "Voltage V (V)", ylabel = "Current I (mA)",
               title = "Effect of Initial State R_init (Biolek p=2)", legend = :topleft)
for (k, (pt, out)) in enumerate(sw)
    plot!(p_rinit, out["V(IN)"], -out["I(V1)"] .* 1e3;
          color = PALETTE[mod1(k, length(PALETTE))],
          label = @sprintf("R_init = %g kΩ", pt.rinit / 1e3))
end

fig = plot(p_win, p_iv, p_st, p_rinit;
           layout = (2, 2), size = (1200, 840),
           plot_title = "Memristor Window Functions & Initial Condition Sensitivity (Jyce + Xyce)",
           plot_titlefontsize = 12)
save_fig(fig, "02_windows_and_rinit.png")
