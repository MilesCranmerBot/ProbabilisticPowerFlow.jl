@testsnippet Horizon begin
    using ProbabilisticPowerFlow: covers_horizon, timestep_qoi, reduce_horizon
    using Distributions: Normal
    using Statistics: mean

    const V = VoltageMagnitude(5)
    const BAND = ViolationEvent(V, 0.95, 1.05)
    const HIGHEST = OverHorizon(maximum, V)
    const VALUES = [1.0, 1.1, 0.9, 1.02]
end

@testitem "OverHorizon reduces the values of a horizon to one" setup = [Horizon] tags =
    [:unit, :fast] begin
    @test timestep_qoi(HIGHEST) == V
    @test reduce_horizon(HIGHEST, VALUES) == 1.1
    @test reduce_horizon(OverHorizon(minimum, V), VALUES) == 0.9
    @test reduce_horizon(OverHorizon(mean, V), VALUES) ≈ 1.005
    @test @inferred(reduce_horizon(HIGHEST, VALUES)) isa Float64
end

@testitem "OverHorizon and ViolationEvent nest both ways" setup = [Horizon] tags =
    [:unit, :fast] begin
    # is the highest value above the limit
    exceeded = ViolationEvent(HIGHEST, -Inf, 1.05)
    @test timestep_qoi(exceeded) == V
    @test reduce_horizon(exceeded, VALUES) == 1.0
    @test reduce_horizon(exceeded, [1.0, 1.04]) == 0.0

    # which part of the horizon is outside the band
    share = OverHorizon(mean, BAND)
    @test timestep_qoi(share) == BAND
    @test reduce_horizon(share, [0.0, 1.0, 1.0, 0.0]) == 0.5

    # is it outside the band for more than a quarter of the horizon
    too_long = ViolationEvent(share, -Inf, 0.25)
    @test timestep_qoi(too_long) == BAND
    @test reduce_horizon(too_long, [0.0, 1.0, 1.0, 0.0]) == 1.0
end

@testitem "A QoI knows whether it covers the horizon" setup = [Horizon] tags =
    [:unit, :fast] begin
    @test !covers_horizon(V)
    @test !covers_horizon(BAND)
    @test covers_horizon(HIGHEST)
    @test covers_horizon(ViolationEvent(HIGHEST, -Inf, 1.05))

    # a value for the whole horizon cannot be reduced a second time
    @test_throws ArgumentError OverHorizon(mean, HIGHEST)
    @test_throws ArgumentError OverHorizon(mean, ViolationEvent(HIGHEST, -Inf, 1.05))
end

@testitem "OverHorizon compares equal by value" setup = [Horizon] tags = [:unit, :fast] begin
    @test OverHorizon(maximum, VoltageMagnitude(5)) == HIGHEST
    @test OverHorizon(minimum, V) != HIGHEST
    @test OverHorizon(maximum, VoltageMagnitude(4)) != HIGHEST
end

@testitem "PPFProblem rejects a QoI that does not match its model" setup = [Horizon] tags =
    [:unit, :fast] begin
    using Copulas: IndependentCopula

    struct NoBackend <: AbstractPFBackend end

    load = [Assignment("load", ComponentRef(ComponentField.Pd, 1))]
    snapshot = UncertaintyModel([GermVariable("load", Normal())], load)
    temporal = TemporalModel(
        [GermProcess("load", Normal(), 4)], load; time = IndependentCopula(4),
    )
    exceeded = ViolationEvent(HIGHEST, -Inf, 1.05)

    @test PPFProblem(NoBackend(), snapshot, [V, BAND]).qois == [V, BAND]
    @test_throws ArgumentError PPFProblem(NoBackend(), snapshot, [V, HIGHEST])
    @test_throws ArgumentError PPFProblem(NoBackend(), snapshot, [exceeded])

    @test PPFProblem(NoBackend(), temporal, [HIGHEST, exceeded]).qois == [HIGHEST, exceeded]
    @test_throws "OverHorizon(maximum, VoltageMagnitude(5))" PPFProblem(
        NoBackend(), temporal, [V],
    )
    @test_throws ArgumentError PPFProblem(NoBackend(), temporal, [HIGHEST, BAND])
end
