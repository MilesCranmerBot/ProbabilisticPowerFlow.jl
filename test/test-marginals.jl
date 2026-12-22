@testitem "EmpiricalMarginal interpolates between the values" tags = [:unit, :fast] begin
    using Distributions: cdf, quantile
    values = [4.0, 1.0, 2.0]
    d = EmpiricalMarginal(values)

    # value i of N sits at i / (N + 1)
    @test quantile.(d, [0.25, 0.5, 0.75]) ≈ [1.0, 2.0, 4.0]
    @test quantile(d, 0.625) ≈ 3.0
    @test cdf.(d, [1.0, 2.0, 3.0]) ≈ [0.25, 0.5, 0.625]

    # the input is copied, not sorted in place
    @test values == [4.0, 1.0, 2.0]
end

@testitem "EmpiricalMarginal stays within the data" tags = [:unit, :fast] begin
    using Distributions: cdf, quantile
    using Random: Xoshiro
    d = EmpiricalMarginal([4.0, 1.0, 2.0])

    @test (minimum(d), maximum(d)) == (1.0, 4.0)
    @test quantile(d, 0.0) == quantile(d, 0.1) == 1.0
    @test quantile(d, 1.0) == quantile(d, 0.9) == 4.0
    @test cdf(d, 0.99) == 0.0
    @test cdf(d, 4.0) == 1.0
    @test all(x -> 1.0 <= x <= 4.0, rand(Xoshiro(1), d, 1000))
end

@testitem "EmpiricalMarginal cdf inverts its quantile" tags = [:unit, :fast] begin
    using Distributions: cdf, quantile
    using Random: Xoshiro
    N = 71
    d = EmpiricalMarginal(randn(Xoshiro(1), N))
    for p in range(1 / (N + 1), N / (N + 1) - 1.0e-9; length = 50)
        @test cdf(d, quantile(d, p)) ≈ p
    end
end

@testitem "EmpiricalMarginal handles repeated values and rejects bad input" tags =
    [:unit, :fast] begin
    using Distributions: cdf, quantile
    d = EmpiricalMarginal([1, 2, 2, 3])
    @test quantile(d, 0.5) == 2.0
    @test cdf(d, 2.0) ≈ 0.6
    @test cdf(d, 1.5) ≈ 0.3

    single = EmpiricalMarginal([5.0])
    @test quantile(single, 0.3) == 5.0
    @test (cdf(single, 4.9), cdf(single, 5.0)) == (0.0, 1.0)

    @test_throws ArgumentError EmpiricalMarginal(Float64[])
    @test_throws ArgumentError EmpiricalMarginal([1.0, NaN])
    @test_throws ArgumentError EmpiricalMarginal([1.0, Inf])
end

@testitem "EmpiricalMarginal works in both uncertainty models" tags = [:unit, :fast] begin
    using Copulas: GaussianCopula
    using Distributions: quantile
    using Random: Xoshiro
    using Statistics: mean

    assigns = [Assignment("a", ComponentRef(ComponentField.Pd, 1))]
    d = EmpiricalMarginal([1.0, 2.0, 4.0])
    @test to_physical(UncertaintyModel([GermVariable("a", d)], assigns), [0.625]) ≈ [3.0]

    # one marginal per timestep from a days × timesteps matrix, whose level rises over the day
    T = 4
    days = randn(Xoshiro(1), 71, T) .+ (1:T)'
    process = GermProcess("a", [EmpiricalMarginal(x) for x in eachcol(days)])
    R = [0.9^abs(s - t) for s in 1:T, t in 1:T]
    m = TemporalModel([process], assigns; time = GaussianCopula(R))
    rng = Xoshiro(2)
    X = reduce(vcat, (to_physical(m, rand(rng, T)) for _ in 1:20_000))
    for t in 1:T
        @test extrema(X[:, t]) == extrema(days[:, t])
        @test mean(X[:, t] .<= quantile(process.dists[t], 0.8)) ≈ 0.8 atol = 0.015
    end
end

@testitem "EmpiricalMarginal prints compactly" tags = [:unit, :fast] begin
    d = EmpiricalMarginal([4.0, 1.0, 2.0])
    @test string(d) == "EmpiricalMarginal(3 values from 1.0 to 4.0)"
end
