"""
    AbstractQoI

A scalar quantity of interest extracted from a solved power flow state via
[`extract`](@ref).
"""
abstract type AbstractQoI end

"""
    VoltageMagnitude(bus)

Voltage magnitude at `bus`, in per unit.
"""
struct VoltageMagnitude <: AbstractQoI
    bus::Int
end

"""
    VoltageAngle(bus)

Voltage angle at `bus`, in radians.
"""
struct VoltageAngle <: AbstractQoI
    bus::Int
end

"""
    BranchActivePower(from, to)

Active power flow on the branch `from → to`, measured at the `from` end, in per
unit.
"""
struct BranchActivePower <: AbstractQoI
    from::Int
    to::Int
end

"""
    BranchReactivePower(from, to)

Reactive power flow on the branch `from → to`, measured at the `from` end, in per
unit.
"""
struct BranchReactivePower <: AbstractQoI
    from::Int
    to::Int
end

"""
    GeneratorReactivePower(gen)

Reactive power output of generator `gen`, in per unit. The generator needs
[`ReactiveLimits`](@ref).

At a limit the value is exactly the `qmin` or `qmax` of the network data, so the share of
samples with that value estimates how often the generator is at its limit. Generators at one
bus each use the same fraction of their own range.
"""
struct GeneratorReactivePower <: AbstractQoI
    gen::Int
end

"""
    ShuntSusceptance(shunt)

Susceptance of shunt `shunt`, in per unit. For a [`SwitchedShunt`](@ref) this is the step it
ended on, so the share of samples at a step estimates how often that step is used.
"""
struct ShuntSusceptance <: AbstractQoI
    shunt::Int
end

"""
    ViolationEvent(qoi, lo, hi)

Indicator QoI: 1.0 when `qoi` falls outside `[lo, hi]`, 0.0 otherwise.

It is defined as a QoI rather than retrieved through post processing, so that rare-event
methods such as importance sampling and subset simulation can dispatch on it and target
the specific event they're looking for. The Monte Carlo mean is the violation
probability of the event.
"""
struct ViolationEvent{Q <: AbstractQoI} <: AbstractQoI
    qoi::Q
    lo::Float64
    hi::Float64
end

"""
    violates(v::ViolationEvent, x)

True when `x` lies outside the band `[v.lo, v.hi]`.
"""
violates(v::ViolationEvent, x::Real) = !(v.lo <= x <= v.hi)

function extract(state, b::AbstractPFBackend, v::ViolationEvent)
    x = extract(state, b, v.qoi)
    return Float64(violates(v, x))
end

"""
    OverHorizon(f, qoi)

One value for a whole horizon of a [`TemporalModel`](@ref). `qoi` is read after the power
flow of each timestep, and `f` turns the vector of `T` values into one number.

```julia
v = VoltageMagnitude(5)

# highest voltage of the day
OverHorizon(maximum, v)

# the voltage exceeds 1.05 at some point during the day
ViolationEvent(OverHorizon(maximum, v), -Inf, 1.05)

# share of the day that the voltage is outside its limits, with `mean` from Statistics
OverHorizon(mean, ViolationEvent(v, 0.95, 1.05))
```

Results are looked up by comparing QoIs. Two anonymous functions are never equal, so give
`f` a name or keep the QoI in a variable.
"""
struct OverHorizon{F, Q <: AbstractQoI} <: AbstractQoI
    f::F
    qoi::Q

    function OverHorizon(f::F, qoi::Q) where {F, Q <: AbstractQoI}
        if covers_horizon(qoi)
            throw(ArgumentError("$(qoi) already covers the horizon, it cannot be reduced again"))
        end
        return new{F, Q}(f, qoi)
    end
end

"""
    covers_horizon(q::AbstractQoI)

True when `q` has one value per horizon, false when it has one value per timestep.
"""
covers_horizon(::AbstractQoI) = false
covers_horizon(::OverHorizon) = true
covers_horizon(v::ViolationEvent) = covers_horizon(v.qoi)

"""
    timestep_qoi(q)

The quantity to extract at each timestep for a `q` that covers the horizon.
"""
timestep_qoi(q::OverHorizon) = q.qoi
timestep_qoi(v::ViolationEvent) = timestep_qoi(v.qoi)

"""
    path_quantities(qois)

The quantities to extract at each timestep for `qois` that cover the horizon. QoIs that
reduce the same quantity share one entry.
"""
path_quantities(qois::Vector{AbstractQoI}) =
    unique(AbstractQoI[timestep_qoi(q) for q in qois])

"""
    reduce_horizon(q, values)

The value of `q` over the horizon, from the `values` of `timestep_qoi(q)` at each timestep.
"""
reduce_horizon(q::OverHorizon, values::AbstractVector{Float64}) = Float64(q.f(values))
reduce_horizon(v::ViolationEvent, values::AbstractVector{Float64}) =
    Float64(violates(v, reduce_horizon(v.qoi, values)))
