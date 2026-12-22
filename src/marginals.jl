"""
    EmpiricalMarginal(values)

The empirical distribution of measured `values`, with linear interpolation between them. Use
it as the marginal of a [`GermVariable`](@ref) or of one timestep of a [`GermProcess`](@ref)
when no parametric family fits the data.

The `i`-th smallest of `N` values sits at probability `i / (N + 1)`. Values between two
measurements are interpolated, which keeps the quantile function continuous.

The distribution never leaves the range of the data. The smallest and the largest value each
keep a probability of `1 / (N + 1)`, and anything beyond them has probability zero. An event
that needs a more extreme value than measured is therefore never sampled.

```julia
# `days` holds one measured day per row and one timestep per column
load = GermProcess("load", [EmpiricalMarginal(x) for x in eachcol(days)])
```
"""
struct EmpiricalMarginal <: ContinuousUnivariateDistribution
    sorted::Vector{Float64}

    function EmpiricalMarginal(values::AbstractVector{<:Real})
        if isempty(values)
            throw(ArgumentError("an EmpiricalMarginal needs at least one value"))
        end
        if !all(isfinite, values)
            throw(ArgumentError("the values of an EmpiricalMarginal must be finite"))
        end
        return new(sort!(collect(Float64, values)))
    end
end

Base.minimum(d::EmpiricalMarginal) = first(d.sorted)
Base.maximum(d::EmpiricalMarginal) = last(d.sorted)

function Statistics.quantile(d::EmpiricalMarginal, p::Real)
    (; sorted) = d
    N = length(sorted)
    # position in the sorted values, where value i sits at p = i / (N + 1)
    h = p * (N + 1)
    if h <= 1
        return sorted[1]
    elseif h >= N
        return sorted[N]
    end
    i = floor(Int, h)
    return sorted[i] + (h - i) * (sorted[i + 1] - sorted[i])
end

function Distributions.cdf(d::EmpiricalMarginal, x::Real)
    (; sorted) = d
    N = length(sorted)
    if x < sorted[1]
        return 0.0
    elseif x >= sorted[N]
        return 1.0
    end
    # sorted[i] <= x < sorted[i + 1], also when values are repeated
    i = searchsortedlast(sorted, x)
    return (i + (x - sorted[i]) / (sorted[i + 1] - sorted[i])) / (N + 1)
end
