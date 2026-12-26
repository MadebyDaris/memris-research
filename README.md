# Memristive Computing: Device Physics, Crossbar Architectures, and Scalable Simulation

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](paper/memristor-sota.pdf)

Repository for the paper **"Memristive Computing: Device Physics, Crossbar Architectures, and Scalable Simulation"**. 
This project provides a comprehensive analysis of memristors, resistive switching, and their application to neuromorphic computing and in-memory computation, accompanied by both a lightweight pure-Julia simulation framework and integration with the high-performance Xyce simulator.

---

## The Paper

The full document explores:
- **Theoretical Foundations**: The "fourth circuit element" proposed by Leon Chua and the HP Labs physical realization.
- **Resistive Switching Physics**: ECM/VCM mechanisms and bipolar vs. unipolar switching behaviors.
- **Crossbar Architectures**: Matrix-Vector Multiplication (MVM) engines, comparing Passive 0T1R and Active 1T1R arrays.  
- **Circuit Simulation & Modeling**: Device nonlinearity tradeoffs and Non-idealities such as IR Drop formulations and Read Noise.
- **Large-Scale Simulation Framework**: Introducing custom-built Julia packages mapping abstract memristive models to robust Spice engines.

## Repository Structure

The source code, papers, and simulation examples are organized as follows:

```
memristor-sota/
├── MemristorODE/            # Pure-Julia ODE-based simulator
├── XyceSim/                 # Julia interface for the parallel Xyce simulator
│   └── models/              # Xyce device models (memristor.va Verilog-A source)
├── examples/                # 13 Jyce/Xyce memristor & crossbar scripts + figures/
├── paper/                   # The paper: memristor-sota.qmd, figures/, bibliography, outputs
└── archive/                 # Old drafts, backups and early experiments (not maintained)
```

Render the paper from `paper/`: `quarto render memristor-sota.qmd`.

## Simulation Frameworks

This repository introduces a unified codebase for advanced scalable memristor simulation, written natively in Julia:

### 1. `MemristorODE` (Pure Julia)
A lightweight standalone ODE-based memristor simulation package supporting **Threshold** and industry-standard **VTEAM** models. It models device parameters explicitly without needing external circuit simulators.

- **Matrix Vector Multiplications**
- **IR Drop Analysis**: Utilizes Sparse Modified Nodal Analysis (MNA) to trace voltage degradation natively across arrays.
- **ForwardDiff.jl Integration**: Demonstrates differentiable programming to extract gradients—the fundamental step toward Hardware-Aware Neural Network Training directly on memristor physics limits.

![Differentiable Simulation](paper/figures/differentiable_sim.png)
![Model Comparison](paper/figures/model_comparison.png)

```julia
using MemristorODE

# Build array & Define inputs
xbar = CrossbarArray(32, 32, R_on=1e3, R_off=100e3)
V_in = rand(32)

# MNA IR drop simulation
I_out = simulate_crossbar_mvm_with_ir(xbar, V_in) 
```

### 2. `XyceSim` (Parallel Xyce Wrapper)
A high-performance scalable wrapper that bridges analytical Julia layouts with **Sandia National Labs' open-source Xyce simulator** using `Jyce`.

- Enables extreme-scale crossbar netlist generation via the ADMS memristor plugins.
- Allows rigorous validation of abstract threshold models against industry-level SPICE engines.

```julia
using XyceSim

sim = XyceSim.create_simulator()
xbar = XyceSim.create_crossbar_array(32, 32)
results = XyceSim.run_and_plot_crossbar(sim, xbar)
```

## Key Results

### Architecture Comparisons
Using LTSpice formulations mapping passive (0T1R) against active selections (1T1R) which reduce sneak-path currents drastically while raising footprint sizes.

![Passive Crossbar](paper/figures/passivecbaSim.png)

### Scalability bounds & IR Drop Array Distortions
Wire resistance poses significant voltage attention in larger arrays (the "IR drop" problem). Mapping the voltage node degradation isolates scaling limits for reliable neuromorphic edge inferencing.

![IR Drop Map](paper/figures/ir_drop_map.png)

Simulation timings benchmarked for crossbar arrays demonstrate the efficiency of our pure-Julia IR analytical approach against traditional formulations:

![Scalability Benchmark](paper/figures/scalability_plot.png)

## Jyce Examples Gallery

The [`examples/`](examples/) directory contains 13 standalone Julia scripts using **Jyce** (with Xyce) covering device physics, crossbar architectures, array size scaling, non-idealities, in-memory computing, high-frequency parasitics, and cross-validation against `MemristorODE`. See [`examples/README.md`](examples/README.md) for full details.

```bash
# Run all 13 examples and regenerate all figures
julia --project=scripts examples/run_all.jl
```

### Single Memristor & Device Physics

- **Frequency scaling** ([`01_single_memristor_frequency.jl`](examples/01_single_memristor_frequency.jl)) — Pinched hysteresis loops across 0.5–25 Hz, `1/f` loop-area collapse, state `x(t)`, and resistance `R(t)`.
  ![Pinched Hysteresis vs Frequency](examples/figures/01_pinched_hysteresis_freq.png)
- **Window functions & initial state** ([`02_memristor_window_and_init_states.jl`](examples/02_memristor_window_and_init_states.jl)) — Joglekar, Biolek, and linear windows plus an initial-resistance `Rinit` sweep.
  ![Memristor Windows and Initial States](examples/figures/02_windows_and_rinit.png)
- **Synaptic LTP/LTD plasticity** ([`03_pulse_potentiation_depression.jl`](examples/03_pulse_potentiation_depression.jl)) — `PWL` SET/READ/RESET pulse trains on a voltage-threshold memristor with non-destructive sub-threshold reads.
  ![Synaptic LTP/LTD Pulse Trains](examples/figures/03_synaptic_ltp_ltd.png)
- **Composite topologies & signed bridge** ([`04_memristor_bridge_and_series_parallel.jl`](examples/04_memristor_bridge_and_series_parallel.jl)) — Single, series, anti-series (complementary), parallel, and 4-memristor Wheatstone-like bridge.
  ![Composite Memristor Topologies](examples/figures/04_memristor_topologies.png)

### Crossbar Architectures, Sizing & Parasitics

- **Passive 0T1R sneak paths & bias schemes** ([`05_passive_crossbar_sneak_paths.jl`](examples/05_passive_crossbar_sneak_paths.jl)) — Grounded, floating, `V/2`, and `V/3` biasing across `2×2`–`32×32`, plus cell-current map and pattern blur.
  ![Sneak Paths and Bias Schemes](examples/figures/05_sneak_paths_bias_schemes.png)
- **0T1R vs 1T1R vs 1S1R comparison** ([`06_passive_vs_1t1r_vs_1s1r.jl`](examples/06_passive_vs_1t1r_vs_1s1r.jl)) — Single-cell selectivity, worst-case read margin, power vs size, and NMOS gate-voltage sweep.
  ![Cell Architecture Comparison](examples/figures/06_arch_0t1r_1t1r_1s1r.png)
- **Size, aspect ratio & wire-resistance scaling** ([`07_crossbar_size_ir_drop.jl`](examples/07_crossbar_size_ir_drop.jl)) — Square arrays (`4×4`–`64×64`), column current sag, fixed-area aspect ratios (`4×64` to `64×4`), and `r_w` sweep.
  ![Crossbar Size and Aspect Ratio IR Drop](examples/figures/07_crossbar_size_ir_drop.png)
- **Driver & sensing schemes** ([`08_crossbar_driver_schemes.jl`](examples/08_crossbar_driver_schemes.jl)) — Single-sided, dual-sided, and quad-sided routing on a `16×16` array with 2D cell-voltage maps.
  ![Driver and Sensing Routing Schemes](examples/figures/08_driver_sensing_schemes.png)
- **Dynamic memristor crossbar** ([`09_dynamic_memristor_crossbar.jl`](examples/09_dynamic_memristor_crossbar.jl)) — Half-select transient programming and row-by-row readout of a `3×3` threshold-memristor array.
  ![Dynamic 3x3 Memristor Crossbar](examples/figures/09_dynamic_memristor_crossbar.png)
- **AC parasitics & bandwidth vs size** ([`13_crossbar_ac_parasitics.jl`](examples/13_crossbar_ac_parasitics.jl)) — Bode magnitude and unwrapped phase, `-3 dB` bandwidth collapse, and step settling from `4×4` to `24×24`.
  ![Crossbar AC Bandwidth and Step Response](examples/figures/13_crossbar_ac_bandwidth.png)

### Applications, Reliability & Benchmarks

- **In-memory Sobel edge detection** ([`10_mvm_image_convolution.jl`](examples/10_mvm_image_convolution.jl)) — Differential `9×6` crossbar convolution on a `24×24` image across `r_w = 0–250 Ω`.
  ![In-Memory Crossbar Edge Detection](examples/figures/10_crossbar_edge_detection.png)
- **Variability, stuck-at faults & quantization** ([`11_crossbar_variability_and_stuck_faults.jl`](examples/11_crossbar_variability_and_stuck_faults.jl)) — `16×16` Monte Carlo study of `σ_G`, SA0/SA1 faults, 1–6 bit precision, and finite on/off ratio.
  ![Variability, Faults, Precision, and On/Off Ratio](examples/figures/11_variability_faults_quantization.png)
- **Jyce (Xyce) vs `MemristorODE` benchmark** ([`12_jyce_vs_memristorode_benchmark.jl`](examples/12_jyce_vs_memristorode_benchmark.jl)) — Column-current parity, accuracy across linear/`sinh`/NMOS models, and runtime scaling up to `64×64`.
  ![Jyce vs MemristorODE Benchmark](examples/figures/12_jyce_vs_memristorode.png)

## Getting Started

Ensure you have **Julia 1.11+** installed alongside Python frameworks if extracting metric plots externally.

To set up either simulation package locally via Julia REPL Pkg mode:

```bash
# Clone the repository
git clone https://github.com/MadeByDaris/memristor-sota.git
cd memristor-sota

# Add the pure Julia Memristor engine
julia -e 'using Pkg; Pkg.develop(path="MemristorODE")'

# Add the Xyce wrapper (requires Jyce package and Xyce binaries)
julia -e 'using Pkg; Pkg.develop(path="XyceSim")'
```

For executing GUI-based SPICE models directly, the `archive/memris-research/spice` folder contains localized Biolek model `.sub` implementations and `memristor.asy` schematic symbols for **LTSpice**.

## Key References

- L. Chua (1971). "Memristor—The missing circuit element." *IEEE Trans. Circuit Theory*
- D. Strukov, et al. (2008). "The missing memristor found." *Nature*
- Z. Biolek, et al. (2009). "SPICE model of memristor with nonlinear dopant drift"
- S. Kvatinsky, et al. (2015). "VTEAM: A general model for voltage-controlled memristors." 

*(For a more thorough reading list, refer directly to `bibliography.bib` and the references index in the paper).*

---

**Daris Idirene** — Université Paris-Saclay  
*Faculty of Sciences - E3A Program*
