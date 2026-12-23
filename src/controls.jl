"""
    AbstractControl

A voltage control on one network component. It says what the device does, and an
[`AbstractControlMethod`](@ref) says how it is solved. See [`ReactiveLimits`](@ref) and
[`SwitchedShunt`](@ref).
"""
abstract type AbstractControl end

"""
    ReactiveLimits(gen)

Keeps the reactive power of generator `gen` between the `qmin` and `qmax` of the network data.

Within its limits the generator holds its bus at the voltage setpoint. At `qmax` the voltage
can only fall below the setpoint, and at `qmin` it can only rise above it.
"""
struct ReactiveLimits <: AbstractControl
    gen::Int
end

"""
    SwitchedShunt(shunt; steps, vset)

A shunt that switches between the susceptances `steps` to hold the voltage at its bus near
`vset`, all in per unit. A negative step is a reactor, which lowers the voltage.

The shunt is first solved as if it could take any value between its lowest and highest step.
It is then fixed at the nearest step and the power flow is solved again. A real controller can
end on another step, since it often has a deadband and a delay.

The shunt has to be at a PQ bus, and a bus can have only one switched shunt. The susceptance
`bs` in the network data is ignored.
"""
struct SwitchedShunt <: AbstractControl
    shunt::Int
    steps::Vector{Float64}
    vset::Float64

    function SwitchedShunt(shunt::Integer; steps::AbstractVector{<:Real}, vset::Real)
        if isempty(steps) || !all(isfinite, steps)
            throw(ArgumentError("steps must be finite and not empty, got $(steps)"))
        end
        if !(0 < vset < Inf)
            throw(ArgumentError("vset must be positive and finite, got $(vset)"))
        end
        return new(shunt, sort(unique(steps)), vset)
    end
end

"""
    AbstractControlMethod

How a backend solves its controls. See [`NormalMap`](@ref).
"""
abstract type AbstractControlMethod end

"""
    NormalMap(; scale = nothing)

Solves the controls inside the Newton iterations of the power flow, without an outer loop.

`scale` is the voltage change in per unit for each per unit that a device falls short at its
limit. It changes the path of the solver and not the solution. With `nothing` the backend
picks a scale for each bus.

The sparsity pattern of the Jacobian does not change when a device reaches a limit. A solver from
NonlinearSolve.jl with KLU then needs only one symbolic factorization for all samples, which makes
it faster than the default `NativeNewton` for [`ReactiveLimits`](@ref):

```julia
using NonlinearSolve, LinearSolve

alg = NewtonRaphson(
    linsolve = KLUFactorization(check_pattern = false),
    linesearch = LiFukushimaLineSearch(),
)
backend = PowerModelsBackend(data; controls, alg)
```

With a [`SwitchedShunt`](@ref) the default `NativeNewton` is the safer choice. A solver can jump
between the two ends of the range of a device and never converge, and not every line search
prevents that. Check the failed samples of the result when choosing another solver.
"""
struct NormalMap <: AbstractControlMethod
    scale::Union{Nothing, Float64}

    function NormalMap(; scale::Union{Nothing, Real} = nothing)
        # written with ! so that NaN is rejected too
        if scale !== nothing && !(0 < scale < Inf)
            throw(ArgumentError("scale must be positive and finite, got $(scale)"))
        end
        return new(scale)
    end
end

# The normal map of the box [lo, hi] for one control device. Inside the box the device
# value u is s and the voltage v is held at vset. Outside it u stays at the limit and the
# excess of s moves the voltage, v = vset - σ scale (s - u). σ is 1 when a larger u raises
# the voltage and -1 when it lowers it. Returns u, v and their derivatives in s. At a kink
# it takes the inside slope, which is the PV bus.
function box_map(lo, hi, vset, scale, σ, s)
    if s > hi
        return hi, 0.0, vset - σ * scale * (s - hi), -σ * scale
    elseif s < lo
        return lo, 0.0, vset - σ * scale * (s - lo), -σ * scale
    end
    return s, 1.0, vset, 0.0
end

# box_map maps s to voltage v.
# At the setpoint every s in [lo, hi] gives v, so it
# returns the device value u.
function box_slot(lo, hi, vset, scale, σ, v, u)
    d = (vset - v) / (σ * scale)
    if d > 0
        return hi + d
    elseif d < 0
        return lo + d
    end
    return u
end
