@testitem "NormalMap validates its scale" tags = [:unit, :fast] begin
    @test NormalMap() isa AbstractControlMethod
    @test NormalMap().scale === nothing
    @test NormalMap(scale = 1).scale === 1.0

    for scale in (0, -1, Inf, NaN)
        @test_throws ArgumentError NormalMap(; scale)
    end
end

@testitem "ReactiveLimits is a control on one generator" tags = [:unit, :fast] begin
    @test ReactiveLimits(3) isa AbstractControl
    @test ReactiveLimits(3).gen == 3
end

@testitem "box_map holds the setpoint inside the box and the limit outside" tags =
    [:unit, :fast] begin
    using ProbabilisticPowerFlow: box_map
    lo, hi, vset, scale = -1.0, 2.0, 1.05, 0.1

    @test [box_map(lo, hi, vset, scale, 1, 0.5)...] ≈ [0.5, 1.0, 1.05, 0.0]

    # a larger u raises the voltage, so past hi the voltage falls below vset
    @test [box_map(lo, hi, vset, scale, 1, 3.0)...] ≈ [2.0, 0.0, 0.95, -0.1]
    @test [box_map(lo, hi, vset, scale, 1, -2.0)...] ≈ [-1.0, 0.0, 1.15, -0.1]

    # a larger u lowers the voltage, so past hi the voltage rises above vset
    @test [box_map(lo, hi, vset, scale, -1, 3.0)...] ≈ [2.0, 0.0, 1.15, 0.1]
    @test [box_map(lo, hi, vset, scale, -1, -2.0)...] ≈ [-1.0, 0.0, 0.95, 0.1]
end

@testitem "box_map takes the inside slope at a kink" tags = [:unit, :fast] begin
    using ProbabilisticPowerFlow: box_map

    for σ in (1, -1), s in (-1.0, 2.0)
        @test [box_map(-1.0, 2.0, 1.05, 0.1, σ, s)...] ≈ [s, 1.0, 1.05, 0.0]
    end
end

@testitem "box_map derivatives match a finite difference" tags = [:unit, :fast] begin
    using ProbabilisticPowerFlow: box_map
    f(σ, s) = box_map(-1.0, 2.0, 1.05, 0.1, σ, s)
    h = 1.0e-6

    for σ in (1, -1), s in (-2.0, 0.5, 3.0)
        u, du, v, dv = f(σ, s)
        up, _, vp, _ = f(σ, s + h)
        um, _, vm, _ = f(σ, s - h)
        @test du ≈ (up - um) / (2h) atol = 1.0e-8
        @test dv ≈ (vp - vm) / (2h) atol = 1.0e-8
    end
end

@testitem "box_slot inverts box_map" tags = [:unit, :fast] begin
    using ProbabilisticPowerFlow: box_map, box_slot
    lo, hi, vset, scale = -1.0, 2.0, 1.05, 0.1

    for σ in (1, -1), v in (0.9, 1.2)
        s = box_slot(lo, hi, vset, scale, σ, v, 0.7)
        _, _, back, _ = box_map(lo, hi, vset, scale, σ, s)
        @test back ≈ v
    end

    # at the setpoint the voltage does not fix s, so the device value is returned
    for σ in (1, -1)
        s = box_slot(lo, hi, vset, scale, σ, vset, 0.7)
        @test s == 0.7
        u, _, v, _ = box_map(lo, hi, vset, scale, σ, s)
        @test u == 0.7
        @test v == vset
    end
end
