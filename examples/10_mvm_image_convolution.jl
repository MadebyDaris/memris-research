# 10 - Analog in-memory image convolution (Sobel edge detection) on a Jyce crossbar.
#
# Run: julia --project=scripts examples/10_mvm_image_convolution.jl
#
# Maps signed 3×3 image-processing kernels (Sobel-X, Sobel-Y, Laplacian) onto a
# differential memristor crossbar (G⁺ / G⁻ columns, 9 rows × 6 cols) with wire
# resistance r_w, feeds every 3×3 patch of a synthetic grayscale image through
# Xyce via Jyce, and compares the reconstructed edge map against exact software
# convolution across wire resistances r_w = 0, 10, 50, 150 Ω.

include(joinpath(@__DIR__, "common.jl"))
setup_plots!()
require_native!()

println("10: Analog crossbar image convolution & edge detection (Jyce)...")

# Synthetic 24×24 grayscale test image (bright square + ring + diagonal bar)
H, W = 24, 24
img = zeros(H, W)
for i in 1:H, j in 1:W
    if 4 <= i <= 11 && 4 <= j <= 11
        img[i, j] = 1.0
    end
    d = hypot(i - 16.5, j - 16.5)
    if 3.2 <= d <= 5.5
        img[i, j] = 0.85
    end
    if abs((i + j) - 20) <= 1 && i <= 10 && j >= 12
        img[i, j] = 0.7
    end
end

# Extract all 3×3 patches as columns of a (9 × P) matrix
oh, ow = H - 2, W - 2
patches = hcat([vec(img[i:i+2, j:j+2]) for j in 1:ow for i in 1:oh]...)

# Differential kernels: W = G⁺ - G⁻
K_sx = Float64[-1 0 1; -2 0 2; -1 0 1]
K_sy = Float64[-1 -2 -1; 0 0 0; 1 2 1]
K_lp = Float64[0 -1 0; -1 4 -1; 0 -1 0]
kernels = [vec(K_sx), vec(K_sy), vec(K_lp)]

const G_MIN = 1e-6
const G_MAX = 200e-6
const G_SCALE = (G_MAX - G_MIN) / 4.0   # max |kernel entry| = 4 -> maps to G_MAX

# Build 9 × 6 differential conductance matrix (cols: sx+, sx-, sy+, sy-, lp+, lp-)
Gmat = fill(G_MIN, 9, 6)
for (k, kv) in enumerate(kernels)
    for r in 1:9
        if kv[r] >= 0
            Gmat[r, 2k - 1] = G_MIN + kv[r] * G_SCALE
        else
            Gmat[r, 2k]     = G_MIN + abs(kv[r]) * G_SCALE
        end
    end
end

# Compute exact software Sobel magnitude
sobel_sw = sqrt.((patches' * vec(K_sx)) .^ 2 .+ (patches' * vec(K_sy)) .^ 2)
sobel_sw = reshape(sobel_sw, oh, ow)

function run_crossbar_conv(G::Matrix{Float64}, patches::Matrix{Float64}; rw = 0.0, vscale = 0.2)
    N, M = size(G)
    P = size(patches, 2)
    # Build one reusable netlist using transient PWL? Actually a fast single-circuit DC sweep
    # of patch index isn't needed — use PWL with 1 µs hold per patch to evaluate ALL patches
    # in ONE single Xyce run!
    dt = 1e-6
    ts = collect(0:(P - 1)) .* dt
    ckt = Circuit(; title = "9x6 Differential Conv Crossbar (rw=$(rw))")
    rn(i, j) = Symbol("r$(i)_$(j)")
    cn(i, j) = Symbol("c$(i)_$(j)")
    for i in 1:N
        pts = Tuple{Float64,Float64}[]
        for p in 1:P
            t0 = (p - 1) * dt
            v = patches[i, p] * vscale
            push!(pts, (t0, v))
            p < P && push!(pts, (t0 + 0.99 * dt, v))
        end
        add!(ckt, VoltageSource(Symbol("VR$i"), rn(i, 1), :gnd, PWL(pts)))
        for j in 1:(M - 1)
            add!(ckt, Resistor(Symbol("RW$(i)_$(j)"), rn(i, j), rn(i, j + 1), max(rw, 1e-6)))
        end
    end
    for j in 1:M
        for i in 1:(N - 1)
            add!(ckt, Resistor(Symbol("RC$(i)_$(j)"), cn(i, j), cn(i + 1, j), max(rw, 1e-6)))
        end
        add!(ckt, VoltageSource(Symbol("VS$j"), cn(N, j), :gnd, DC(0.0)))
        output!(ckt, branch_current(Symbol("VS$j")))
    end
    for i in 1:N, j in 1:M
        add!(ckt, Resistor(Symbol("RM$(i)_$(j)"), rn(i, j), cn(i, j), 1.0 / G[i, j]))
    end

    res = simulate(ckt, Transient(dt / 2, (P - 1) * dt; maxstep = dt / 2))
    t = times(res)
    Iout = zeros(P, M)
    for p in 1:P
        k = argmin(abs.(t .- (p - 1) * dt))
        for j in 1:M
            Iout[p, j] = res["I(VS$j)"][k]
        end
    end
    sx = (Iout[:, 1] .- Iout[:, 2]) ./ (vscale * G_SCALE)
    sy = (Iout[:, 3] .- Iout[:, 4]) ./ (vscale * G_SCALE)
    mag = sqrt.(sx .^ 2 .+ sy .^ 2)
    return reshape(mag, oh, ow)
end

rws = [0.0, 20.0, 80.0, 250.0]
edge_maps = Dict{Float64,Matrix{Float64}}()
rel_errs = Float64[]
for rw in rws
    em = run_crossbar_conv(Gmat, patches; rw = rw)
    edge_maps[rw] = em
    push!(rel_errs, 100 * norm(em .- sobel_sw) / norm(sobel_sw))
    @printf("  r_w = %5.1f Ω -> Sobel image rel. error = %.2f%%\n", rw, rel_errs[end])
end

cmax = maximum(sobel_sw)
p0 = heatmap(img; yflip = true, color = :grays, aspect_ratio = :equal, axis = false, title = "Input Image (24×24)")
p1 = heatmap(sobel_sw; yflip = true, color = :magma, clims = (0, cmax), aspect_ratio = :equal, axis = false,
             title = "Software Sobel (Exact)")
p2 = heatmap(edge_maps[0.0]; yflip = true, color = :magma, clims = (0, cmax), aspect_ratio = :equal, axis = false,
             title = @sprintf("Jyce r_w=0 Ω (err %.2f%%)", rel_errs[1]))
p3 = heatmap(edge_maps[20.0]; yflip = true, color = :magma, clims = (0, cmax), aspect_ratio = :equal, axis = false,
             title = @sprintf("Jyce r_w=20 Ω (err %.1f%%)", rel_errs[2]))
p4 = heatmap(edge_maps[250.0]; yflip = true, color = :magma, clims = (0, cmax), aspect_ratio = :equal, axis = false,
             title = @sprintf("Jyce r_w=250 Ω (err %.1f%%)", rel_errs[4]))
p5 = plot(rws, rel_errs; marker = :circle, markersize = 6, color = PALETTE[4],
          xlabel = "Wire resistance r_w (Ω / cell)", ylabel = "Sobel Image Rel. Error (%)",
          title = "Edge-Detection Fidelity vs IR Drop", legend = false)

fig = plot(p0, p1, p2, p3, p4, p5;
           layout = (2, 3), size = (1350, 820),
           plot_title = "In-Memory Analog Image Convolution on a 9×6 Differential Crossbar (Jyce)",
           plot_titlefontsize = 12)
save_fig(fig, "10_crossbar_edge_detection.png")
