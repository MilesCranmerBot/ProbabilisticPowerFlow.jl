"""
    AbstractControl

A voltage control on one network component. It says what the device does, and an
[`AbstractControlMethod`](@ref) says how it is solved. See [`ReactiveLimits`](@ref).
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
    AbstractControlMethod

How a backend solves its controls. See [`NormalMap`](@ref).
"""
abstract type AbstractControlMethod end

"""
    NormalMap(; scale = nothing)

Solves the controls inside the Newton iterations of the power flow, without an outer loop.

`scale` is the voltage change in per unit for each per unit that a device falls short at its
limit. It changes the path of the solver and not the solution. With `nothing` the backend
picks a scale for each bus. A scale far above that can keep a solver without a line search from
converging.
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
