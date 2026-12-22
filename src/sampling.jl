"""
    AbstractPPFMethod

A method to compute the probabilistic power flow. Sampling methods draw points
`u ∈ (0,1)^d` and only call [`to_physical!`](@ref), so any sampler works with any
dependence structure.
"""
abstract type AbstractPPFMethod end

"""
    solve(prob::PPFProblem, method::AbstractPPFMethod; rng, warmstart = :off, scheduler)

Estimate the QoIs of `prob` with `method`. One call runs many deterministic
[`solve!`](@ref) calls on the backend.

  - `rng`: random number generator for the samples, not used by `QuasiMC`.
  - `warmstart`: `:off` starts every solve cold, `:chain` from the previous solution, and
    `:sorted` does the same after sorting the samples by total injection.
    With a [`TemporalModel`](@ref), `:chain` starts each timestep from the one before it, the
    first timestep of a sample is always cold, and `:sorted` is not available.
  - `scheduler`: an OhMyThreads.jl scheduler to solve in parallel, `nothing` to solve one
    sample at a time.
  - `paths`: only for a [`TemporalModel`](@ref). `true` also stores the value at every
    timestep, read with [`qoi_paths`](@ref). The default is `false`.

This is a method of `CommonSolve.solve`, the interface function shared by the SciML
ecosystem, so loading this package next to NonlinearSolve.jl gives one `solve` and no
name clash.
"""
CommonSolve.solve(::PPFProblem, ::AbstractPPFMethod)

"""
    solve_samples(prob, method, U; warmstart = :off, scheduler = nothing) -> PPFResult

Solve one power flow per column of the `d × n` matrix `U`. Diverged samples are kept as
[`FailedSample`](@ref), and results are stored in draw order.
"""
function solve_samples(
        prob::PPFProblem,
        method::AbstractPPFMethod,
        U::AbstractMatrix{<:Real};
        warmstart::Symbol = :off,
        scheduler = nothing,
    )
    (; backend, model, qois) = prob
    check_germ_rows(model, U)
    check_warmstart(warmstart, backend)

    n = size(U, 2)
    X = physical_injections(model, U)
    values = Matrix{Float64}(undef, length(qois), n)
    converged = fill(false, n)

    chained = warmstart != :off
    failures = solve_blocks(scheduler, solve_order(X, warmstart)) do block
        solve_block!(values, converged, prob, U, X, block, chained)
    end
    return sampling_result(method, qois, values, converged, failures, 1)
end

"""
    solve_samples(prob::PPFProblem{<:Any, <:TemporalModel}, method, U; warmstart = :off, scheduler = nothing, paths = false)

Solve `T` power flows per column of `U`, one for each timestep. A sample ends at the first
timestep that diverges, and [`FailedSample`](@ref) records which one that was. `paths = true`
stores the values at every timestep of the converged samples.
"""
function solve_samples(
        prob::PPFProblem{<:AbstractPFBackend, <:TemporalModel},
        method::AbstractPPFMethod,
        U::AbstractMatrix{<:Real};
        warmstart::Symbol = :off,
        scheduler = nothing,
        paths::Bool = false,
    )
    (; backend, model, qois) = prob
    check_germ_rows(model, U)
    check_warmstart(warmstart, backend)
    check_horizon_warmstart(warmstart)

    n = size(U, 2)
    values = Matrix{Float64}(undef, length(qois), n)
    converged = fill(false, n)
    stored = path_storage(paths, model.timesteps, n, length(path_quantities(qois)))

    failures = solve_blocks(scheduler, collect(1:n)) do block
        solve_horizon_block!(values, converged, stored, prob, U, block, warmstart == :chain)
    end
    return sampling_result(
        method, qois, values, converged, failures, model.timesteps, stored,
    )
end

"""
    solve_blocks(f, scheduler, order) -> Vector{FailedSample}

Solve the samples in `order` by dividing into separate blocks.

`order` holds the sample indices. A block is a single slice of it. `f` solves one block and
returns the samples that failed. Every block gets its own state tracked by the backend,
so that warm starts are only re-used within the same block. The scheduler decides how to run the
blocks. If `scheduler` is `nothing`, the blocks are run serially in the current task.

Without a scheduler there is one block. Load OhMyThreads.jl to run the blocks on separate
tasks.
"""
solve_blocks(f, ::Nothing, order) = f(order)

function solve_block!(
        values::Matrix{Float64},
        converged::Vector{Bool},
        prob::PPFProblem,
        U::AbstractMatrix{<:Real},
        X::Matrix{Float64},
        block,
        chained::Bool,
    )
    (; backend, model, qois) = prob
    state = init_state(backend, targets(model))
    failures = FailedSample[]
    warm = false

    for i in block
        info = solve_injections!(state, backend, view(X, :, i), warm)
        warm = chained && info.converged

        if info.converged
            for (k, q) in enumerate(qois)
                values[k, i] = extract(state, backend, q)
            end
            converged[i] = true
        else
            push!(failures, FailedSample(i, collect(Float64, view(U, :, i)), X[:, i], info))
        end
    end
    return failures
end

# Solve one power flow, warm started from the last solution in `state` if `warm`.
function solve_injections!(state, backend::AbstractPFBackend, x, warm::Bool)
    set_injections!(state, backend, x)
    if warm
        return solve!(state, backend; warmstart = state)
    end
    return solve!(state, backend; warmstart = nothing)
end

function solve_horizon_block!(
        values::Matrix{Float64},
        converged::Vector{Bool},
        paths::Union{Nothing, Array{Float64, 3}},
        prob::PPFProblem,
        U::AbstractMatrix{<:Real},
        block,
        chained::Bool,
    )
    (; backend, model, qois) = prob
    T = model.timesteps
    quantities = path_quantities(qois)
    columns = [findfirst(==(timestep_qoi(q)), quantities) for q in qois]

    state = init_state(backend, targets(model))
    x = Matrix{Float64}(undef, length(model.assignments), T)
    germ = Matrix{Float64}(undef, length(model.processes), T)
    y = Matrix{Float64}(undef, T, length(quantities))
    failures = FailedSample[]

    for i in block
        to_physical!(x, model, view(U, :, i), germ)
        stopped = solve_horizon!(y, state, backend, quantities, x, chained)
        if stopped === nothing
            # each QoI gets its own copy, so its function may change the values
            for (k, q) in enumerate(qois)
                values[k, i] = reduce_horizon(q, y[:, columns[k]])
            end
            store_path!(paths, i, y)
            converged[i] = true
        else
            t, info = stopped
            u = collect(Float64, view(U, :, i))
            push!(failures, FailedSample(i, u, x[:, t], info, t))
        end
    end
    return failures
end

function path_storage(paths::Bool, T::Int, n::Int, n_quantities::Int)
    if paths
        return Array{Float64}(undef, T, n, n_quantities)
    end
    return nothing
end

store_path!(::Nothing, i, y) = nothing

function store_path!(paths::Array{Float64, 3}, i, y)
    paths[:, i, :] = y
    return nothing
end

"""
    solve_horizon!(y, state, backend, quantities, x, chained)

Solve the injection path `x`, one column per timestep, and write quantity `k` at timestep
`t` to `y[t, k]`. Returns `nothing` when every timestep converges. Otherwise it stops at the
first one that diverges and returns that timestep and its [`SolveInfo`](@ref).
"""
function solve_horizon!(
        y::Matrix{Float64},
        state,
        backend::AbstractPFBackend,
        quantities::Vector{AbstractQoI},
        x::Matrix{Float64},
        chained::Bool,
    )
    for t in axes(x, 2)
        info = solve_injections!(state, backend, view(x, :, t), chained && t > 1)
        if !info.converged
            return t, info
        end
        for (k, q) in enumerate(quantities)
            y[t, k] = extract(state, backend, q)
        end
    end
    return nothing
end

function physical_injections(model::UncertaintyModel, U::AbstractMatrix{<:Real})
    X = Matrix{Float64}(undef, length(model.assignments), size(U, 2))
    germ = Vector{Float64}(undef, germ_dim(model))
    for i in axes(U, 2)
        to_physical!(view(X, :, i), model, view(U, :, i), germ)
    end
    return X
end

function solve_order(X::Matrix{Float64}, warmstart::Symbol)
    if warmstart == :sorted
        return sortperm(vec(sum(X; dims = 1)))
    end
    return collect(axes(X, 2))
end

const WARMSTART_MODES = (:off, :chain, :sorted)

function check_warmstart(mode::Symbol, backend::AbstractPFBackend)
    if !(mode in WARMSTART_MODES)
        throw(ArgumentError("warmstart must be one of $(WARMSTART_MODES), got $(repr(mode))"))
    end
    if mode != :off && !supports_warmstart(backend)
        throw(
            ArgumentError(
                "warmstart $(repr(mode)) needs a backend that supports warm starts, " *
                    "$(nameof(typeof(backend))) does not",
            ),
        )
    end
    return nothing
end

function check_horizon_warmstart(mode::Symbol)
    if mode == :sorted
        throw(
            ArgumentError(
                "warmstart :sorted reorders samples, but a TemporalModel is solved along " *
                    "its timesteps. Use :chain.",
            ),
        )
    end
    return nothing
end

function check_positive(name::AbstractString, value::Integer)
    if value < 1
        throw(ArgumentError("$(name) must be at least 1, got $(value)"))
    end
    return nothing
end

function check_germ_rows(model::AbstractUncertaintyModel, U::AbstractMatrix)
    if size(U, 1) != germ_dim(model)
        throw(
            DimensionMismatch(
                "sample matrix has $(size(U, 1)) rows, expected germ_dim $(germ_dim(model))",
            ),
        )
    end
    return nothing
end
