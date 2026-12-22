"""
    GermProcess(id, dists)
    GermProcess(id, dist, T)

A named random quantity of the germ over a horizon of timesteps, the counterpart of
[`GermVariable`](@ref) in a [`TemporalModel`](@ref). `dists` holds one marginal
distribution per timestep. The second form uses the same marginal at all `T` timesteps.

The marginals say how large the quantity can be at each timestep. How the timesteps depend on
each other is set by `time` in the `TemporalModel`.

A timestep without uncertainty, such as solar power at night, can use `Dirac(0.0)`.
"""
struct GermProcess{D <: UnivariateDistribution}
    id::String
    dists::Vector{D}

    function GermProcess(id::AbstractString, dists::AbstractVector{<:UnivariateDistribution})
        if isempty(dists)
            throw(ArgumentError("germ process $(repr(id)) has no timesteps"))
        end
        marginals = collect(dists)
        return new{eltype(marginals)}(String(id), marginals)
    end
end

function GermProcess(id::AbstractString, dist::UnivariateDistribution, T::Integer)
    check_positive("T", T)
    return GermProcess(id, fill(dist, T))
end

"""
    TemporalModel(processes, assignments; time, space)

The uncertainty of a horizon of `T` timesteps. Each of the `d` germ processes takes one
value per timestep, and `assignments` map them onto network components as in
[`UncertaintyModel`](@ref).

  - `time` describes how the timesteps of one process move together. It is a copula of
    dimension `T` shared by all processes, or a vector with one copula per process.
  - `space` describes how the processes move together within a timestep. It is a copula of
    dimension `d` and defaults to independence.

As in `UncertaintyModel` a dimension of one has no copula and uses `nothing`.

The model applies `time` along each process first, and `space` across the processes at
each timestep second. The marginals and the copula `space` therefore hold exactly at every
timestep. What happens to `time` depends on the copulas:

  - A shared Gaussian copula with a Gaussian `space` gives the correlation matrix
    `R_space ⊗ R_time`. Every process keeps the time correlation `R_time`.
  - Processes that are independent in space keep exactly their own time copula, whatever its
    type.
  - In any other case a process mixes its own time copula with those of the processes before
    it that it depends on. The result then depends on the order of `processes`.

```julia
load = GermProcess("load", [Normal(mu, 0.1 * mu) for mu in profile])
assignment = Assignment("load", ComponentRef(ComponentField.Pd, 2))
R = [0.97^abs(s - t) for s in 1:96, t in 1:96]
model = TemporalModel([load], [assignment]; time = GaussianCopula(R))
```
"""
struct TemporalModel{C, S, P <: AbstractVector{<:GermProcess}, A <: AbstractVector{<:Assignment}} <:
    AbstractUncertaintyModel
    processes::P
    assignments::A
    time::C
    space::S
    varindex::Vector{Int}   # assignment j reads germ process varindex[j]
    timesteps::Int

    function TemporalModel(
            processes::AbstractVector{<:GermProcess},
            assignments::AbstractVector{<:Assignment},
            time,
            space,
        )
        if isempty(processes)
            throw(ArgumentError("a TemporalModel needs at least one germ process"))
        end
        varindex = assignment_index(getfield.(processes, :id), assignments)
        T = horizon(processes)
        check_time(time, length(processes), T)
        check_dependence("space", space, length(processes), "germ processes")

        procs = collect(processes)
        assigns = collect(assignments)
        return new{typeof(time), typeof(space), typeof(procs), typeof(assigns)}(
            procs, assigns, time, space, varindex, T,
        )
    end
end

TemporalModel(
    processes::AbstractVector{<:GermProcess},
    assignments::AbstractVector{<:Assignment};
    time,
    space = independence(length(processes)),
) = TemporalModel(processes, assignments, time, space)

# The number of timesteps, which all processes must share.
function horizon(processes::AbstractVector{<:GermProcess})
    lengths = [length(p.dists) for p in processes]
    if !allequal(lengths)
        throw(
            DimensionMismatch(
                "germ processes must have the same number of timesteps, got $(lengths)",
            ),
        )
    end
    return first(lengths)
end

check_time(copula, d::Integer, T::Integer) = check_dependence("time", copula, T, "timesteps")

function check_time(copulas::AbstractVector, d::Integer, T::Integer)
    if length(copulas) != d
        throw(
            DimensionMismatch(
                "time has $(length(copulas)) copulas, expected one per germ process, $(d)",
            ),
        )
    end
    for copula in copulas
        check_dependence("time", copula, T, "timesteps")
    end
    return nothing
end

"""
    germ_dim(m::TemporalModel)

Number of uniforms behind one trajectory, `d * T`.
"""
germ_dim(m::TemporalModel) = length(m.processes) * m.timesteps

"""
    targets(m::TemporalModel)

The `ComponentRef`s of the assignments, in the row order of the injection matrix.
"""
targets(m::TemporalModel)::Vector{ComponentRef} = getfield.(m.assignments, :target)

"""
    to_physical!(x, m::TemporalModel, u, germ) -> x

Map one sample of independent uniforms `u ∈ (0,1)^(d T)` to the trajectory `x`, with one
row per assignment and one column per timestep. The first `T` entries of `u` drive the first
process, the next `T` the second. `germ` is a `d × T` work matrix.
"""
function to_physical!(
        x::AbstractMatrix{Float64},
        m::TemporalModel,
        u::AbstractVector{<:Real},
        germ::AbstractMatrix{Float64},
    )
    d, T = length(m.processes), m.timesteps
    for (name, v, dims) in (
            ("u", u, (germ_dim(m),)),
            ("germ", germ, (d, T)),
            ("x", x, (length(m.assignments), T)),
        )
        if size(v) != dims
            throw(DimensionMismatch("$(name) has size $(size(v)), expected $(dims)"))
        end
    end

    # correlate the timesteps of each process, one process per column
    w = Matrix{Float64}(undef, T, d)
    correlate_time!(w, m.time, reshape(u, T, d))
    # a value that rounds to 0 or 1 would be infinite in the space copula
    clamp!(w, eps(), 1 - eps())

    # correlate the processes at each timestep, one timestep per column
    correlate!(germ, m.space, permutedims(w))

    @inbounds for t in 1:T, k in 1:d
        u_kt = clamp(germ[k, t], eps(), 1 - eps())
        germ[k, t] = quantile(m.processes[k].dists[t], u_kt)
    end

    @inbounds for t in 1:T, j in eachindex(m.assignments)
        x[j, t] = m.assignments[j].transform(germ[m.varindex[j], t])
    end
    return x
end

correlate_time!(w, copula, u) = correlate!(w, copula, u)

function correlate_time!(w, copulas::AbstractVector, u)
    for k in eachindex(copulas)
        correlate!(view(w, :, k), copulas[k], view(u, :, k))
    end
    return w
end

"""
    to_physical(m::TemporalModel, u)

Allocating wrapper around [`to_physical!`](@ref).
"""
to_physical(m::TemporalModel, u::AbstractVector{<:Real}) = to_physical!(
    Matrix{Float64}(undef, length(m.assignments), m.timesteps),
    m,
    u,
    Matrix{Float64}(undef, length(m.processes), m.timesteps),
)
