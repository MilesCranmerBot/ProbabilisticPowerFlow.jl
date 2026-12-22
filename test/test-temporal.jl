@testsnippet Temporal begin
    using Copulas
    using Distributions: Normal, LogNormal, Uniform, Dirac, cdf, quantile
    using LinearAlgebra: cholesky, kron
    using Random: Xoshiro
    using Statistics: cor, mean, std

    const T = 6
    ar1(rho) = [rho^abs(s - t) for s in 1:T, t in 1:T]
    const B2 = [1.0 0.8; 0.8 1.0]

    pd(id, load) = Assignment(id, ComponentRef(ComponentField.Pd, load))
    standard(id) = GermProcess(id, Normal(), T)
    const TWO = [pd("a", 1), pd("b", 2)]

    # n trajectories as an n × T matrix per assignment
    function draw(m, n; rng = Xoshiro(1))
        X = [to_physical(m, rand(rng, germ_dim(m))) for _ in 1:n]
        return [reduce(vcat, (x[j:j, :] for x in X)) for j in eachindex(m.assignments)]
    end
end

@testitem "GermProcess holds one marginal per timestep" setup = [Temporal] tags =
    [:unit, :fast] begin
    p = GermProcess("a", [Normal(t, 1.0) for t in 1:T])
    @test length(p.dists) == T
    @test GermProcess("a", Normal(), 3).dists == fill(Normal(), 3)
    @test_throws ArgumentError GermProcess("a", Normal[])
    @test_throws ArgumentError GermProcess("a", Normal(), 0)
end

@testitem "TemporalModel validates its parts" setup = [Temporal] tags = [:unit, :fast] begin
    procs = [standard("a"), standard("b")]
    time = GaussianCopula(ar1(0.9))
    m = TemporalModel(procs, TWO; time)
    @test m isa AbstractUncertaintyModel
    @test germ_dim(m) == 2T
    @test targets(m) == [a.target for a in TWO]
    @test m.space isa IndependentCopula
    @test TemporalModel(procs[1:1], TWO[1:1]; time).space === nothing

    # independent timesteps would be a silent choice, so time has no default
    @test_throws UndefKeywordError TemporalModel(procs, TWO)
    @test_throws ArgumentError TemporalModel(GermProcess{Normal{Float64}}[], TWO; time)
    @test_throws ArgumentError TemporalModel([procs[1], procs[1]], TWO; time)
    @test_throws ArgumentError TemporalModel(procs, TWO[1:1]; time)
    @test_throws ArgumentError TemporalModel(procs, [TWO; pd("c", 3)]; time)
    @test_throws ArgumentError TemporalModel(procs, TWO; time = GaussianCopula(B2))
    @test_throws ArgumentError TemporalModel(procs, TWO; time = nothing)
    @test_throws ArgumentError TemporalModel(procs, TWO; time, space = time)
    @test_throws ArgumentError TemporalModel(procs, TWO; time = [time, GaussianCopula(B2)])
    @test_throws DimensionMismatch TemporalModel(procs, TWO; time = [time])
    short = GermProcess("b", Normal(), T - 1)
    @test_throws DimensionMismatch TemporalModel([procs[1], short], TWO; time)

    @test_throws DimensionMismatch to_physical(m, rand(T))
    @test_throws DimensionMismatch to_physical!(zeros(T, 2), m, rand(2T), zeros(2, T))
    @test_throws DimensionMismatch to_physical!(zeros(2, T), m, rand(2T), zeros(T, 2))
end

@testitem "Gaussian time and space copulas give the Kronecker model" setup = [Temporal] tags =
    [:unit, :fast] begin
    R = ar1(0.9)
    procs = [standard("a"), standard("b")]
    m = TemporalModel(procs, TWO; time = GaussianCopula(R), space = GaussianCopula(B2))
    L = cholesky(kron(B2, R)).L
    for seed in 1:5
        u = rand(Xoshiro(seed), 2T)
        z = L * quantile.(Normal(), u)
        @test to_physical(m, u) ≈ permutedims(reshape(z, T, 2)) atol = 1.0e-8
    end

    # a shared copula is the same as one copy per process
    each = TemporalModel(procs, TWO; time = fill(GaussianCopula(R), 2), space = GaussianCopula(B2))
    u = rand(Xoshiro(1), 2T)
    @test to_physical(each, u) ≈ to_physical(m, u)
end

@testitem "One timestep equals the snapshot model" setup = [Temporal] tags = [:unit, :fast] begin
    dists = [Normal(1.0, 0.2), Normal(2.0, 0.5)]
    space = GaussianCopula(B2)
    snapshot = UncertaintyModel([GermVariable("a", dists[1]), GermVariable("b", dists[2])], TWO, space)
    procs = [GermProcess("a", dists[1:1]), GermProcess("b", dists[2:2])]
    m = TemporalModel(procs, TWO; time = nothing, space)
    u = rand(Xoshiro(1), 2)
    @test vec(to_physical(m, u)) ≈ to_physical(snapshot, u)
end

@testitem "Every timestep keeps its marginal and its transform" setup = [Temporal] tags =
    [:unit, :fast] begin
    # the marginal changes over the day, and the first timestep has no uncertainty
    dists = [t == 1 ? Dirac(0.0) : LogNormal(0.1t, 0.2) for t in 1:T]
    procs = [GermProcess("a", dists), standard("b")]
    assigns = [TWO; Assignment("a", ComponentRef(ComponentField.Qd, 1), AffineTransform(0.5, 1.0))]
    m = TemporalModel(procs, assigns; time = GaussianCopula(ar1(0.9)), space = GaussianCopula(B2))
    a, b, q = draw(m, 20_000)

    @test all(iszero, a[:, 1])
    for t in 2:T, p in (0.1, 0.5, 0.9)
        @test mean(a[:, t] .<= quantile(dists[t], p)) ≈ p atol = 0.015
    end
    @test q ≈ 0.5 .* a .+ 1.0
end

@testitem "Processes keep or blend their time copulas" setup = [Temporal] tags =
    [:unit, :fast] begin
    procs = [standard("a"), standard("b")]
    time = [GaussianCopula(ar1(0.95)), GaussianCopula(ar1(0.3))]

    a, b = draw(TemporalModel(procs, TWO; time), 20_000)
    @test cor(a[:, 1], a[:, 2]) ≈ 0.95 atol = 0.03
    @test cor(b[:, 1], b[:, 2]) ≈ 0.3 atol = 0.03
    @test cor(a[:, 1], b[:, 1]) ≈ 0.0 atol = 0.03

    # correlated in space, the second process takes on part of the first one's pattern
    a, b = draw(TemporalModel(procs, TWO; time, space = GaussianCopula(B2)), 20_000)
    @test cor(a[:, 1], a[:, 2]) ≈ 0.95 atol = 0.03
    @test cor(b[:, 1], b[:, 2]) ≈ 0.8^2 * 0.95 + 0.6^2 * 0.3 atol = 0.03
    for t in 1:T
        @test cor(a[:, t], b[:, t]) ≈ 0.8 atol = 0.03
    end
end

@testitem "Any copula can describe the dependence in time" setup = [Temporal] tags =
    [:unit, :fast] begin
    copula = TCopula(4.0, ar1(0.9))
    m = TemporalModel([standard("a")], TWO[1:1]; time = copula)
    u = rand(Xoshiro(1), T)
    @test vec(to_physical(m, u)) ≈ quantile.(Normal(), inverse_rosenblatt(copula, u))
end

@testitem "Extreme uniforms stay finite" setup = [Temporal] tags = [:unit, :fast] begin
    procs = [standard("a"), standard("b")]
    m = TemporalModel(procs, TWO; time = GaussianCopula(ar1(0.9)), space = GaussianCopula(B2))
    for u in (eps(), 1 - eps())
        @test all(isfinite, to_physical(m, fill(u, 2T)))
    end
end

@testitem "TemporalModel prints compactly" setup = [Temporal] tags = [:unit, :fast] begin
    procs = [standard("a"), standard("b")]
    time = GaussianCopula(ar1(0.9))
    m = TemporalModel(procs, TWO; time)
    @test string(procs[1]) == "GermProcess(\"a\", 6 timesteps)"
    @test string(m) == "TemporalModel(2 germ processes, 6 timesteps, 2 assignments)"
    text = sprint(show, MIME("text/plain"), m)
    @test occursin("├ dependence in time: GaussianCopula(d = 6)", text)
    @test endswith(text, "└ dependence in space: IndependentCopula(d = 2)")

    each = TemporalModel(procs, TWO; time = [time, time])
    text = sprint(show, MIME("text/plain"), each)
    @test occursin("dependence in time: one per process", text)
end
