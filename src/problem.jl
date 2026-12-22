"""
    PPFProblem(backend, model, qois)

The definition of a probabilistic power flow problem.

A `PPFProblem` contains a deterministic power flow backend, an uncertainty
model on its injections, and the quantities of interest we are looking to estimate.

The QoIs must match the model. An [`UncertaintyModel`](@ref) describes one power flow and
takes QoIs such as [`VoltageMagnitude`](@ref). A [`TemporalModel`](@ref) describes a horizon
and takes QoIs built with [`OverHorizon`](@ref).

A method ([`AbstractPPFMethod`](@ref)) takes a problem and returns a [`PPFResult`](@ref).
"""
struct PPFProblem{B <: AbstractPFBackend, M <: AbstractUncertaintyModel}
    backend::B
    model::M
    qois::Vector{AbstractQoI}

    function PPFProblem(
            backend::B,
            model::M,
            qois::AbstractVector,
        ) where {B <: AbstractPFBackend, M <: AbstractUncertaintyModel}
        for q in qois
            check_qoi(model, q)
        end
        return new{B, M}(backend, model, collect(AbstractQoI, qois))
    end
end

function check_qoi(::AbstractUncertaintyModel, q::AbstractQoI)
    if covers_horizon(q)
        throw(ArgumentError("$(q) covers a horizon, which needs a TemporalModel"))
    end
    return nothing
end

function check_qoi(::TemporalModel, q::AbstractQoI)
    if !covers_horizon(q)
        throw(
            ArgumentError(
                "$(q) has one value per timestep, but a TemporalModel needs one value per " *
                    "horizon. Wrap it, for example OverHorizon(maximum, $(q)).",
            ),
        )
    end
    return nothing
end
