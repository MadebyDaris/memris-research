# Run every example script in examples/ and report runtime + generated figures.
#
# Usage:
#   julia --project=scripts examples/run_all.jl
#   julia --project=scripts examples/run_all.jl 05 06   # filter by prefix

using Printf

function main(args)
    all_scripts = sort(filter(f -> occursin(r"^\d\d_.*\.jl$", f), readdir(@__DIR__)))
    scripts = isempty(args) ? all_scripts :
              filter(f -> any(a -> startswith(f, a), args), all_scripts)

    println("Running ", length(scripts), " Jyce memristor & crossbar examples...\n")
    t_total = 0.0
    failed = String[]

    for f in scripts
        path = joinpath(@__DIR__, f)
        @printf("[%s] running...\n", f)
        flush(stdout)
        t0 = time()
        try
            mod = Module(gensym(f))
            Core.eval(mod, :(include(p) = Base.include($mod, p)))
            Base.include(mod, path)
            dt = time() - t0
            t_total += dt
            @printf("[%s] OK (%.1f s)\n\n", f, dt)
        catch e
            dt = time() - t0
            t_total += dt
            push!(failed, f)
            @printf("[%s] FAILED (%.1f s): %s\n\n", f, dt, sprint(showerror, e))
        end
        flush(stdout)
    end

    @printf("Done in %.1f s. Passed: %d / %d\n", t_total, length(scripts) - length(failed), length(scripts))
    if !isempty(failed)
        println("Failed scripts: ", join(failed, ", "))
        exit(1)
    end
end

main(ARGS)
