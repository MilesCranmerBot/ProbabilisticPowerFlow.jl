@testsnippet PathBackend begin
    using Copulas: GaussianCopula, IndependentCopula
    using Distributions: Normal, cdf
    using Random: Xoshiro
    using Statistics: mean

    # A backend whose quantity is the sum of the injections. `fails(x)` marks diverged
    # solves, and `warm` records for each solve whether it was warm started.
    struct SumBackend{F} <: AbstractPFBackend
        fails::F
        warm::Vector{Bool}
    end

    SumBackend(fails = x -> false) = SumBackend(fails, Bool[])

    ProbabilisticPowerFlow.supports_warmstart(::SumBackend) = true
    ProbabilisticPowerFlow.init_state(::SumBackend, refs) = zeros(length(refs))
    ProbabilisticPowerFlow.set_injections!(s, ::SumBackend, x) = copyto!(s, x)

    function ProbabilisticPowerFlow.solve!(s, b::SumBackend; warmstart = nothing)
        push!(b.warm, warmstart !== nothing)
        if b.fails(s)
            return SolveInfo(false, -1, Inf)
        end
        return SolveInfo(true, 1, 0.0)
    end

    ProbabilisticPowerFlow.extract(s, ::SumBackend, ::VoltageMagnitude) = sum(s)

    const T = 5
    const Y = VoltageMagnitude(1)
    const HIGHEST = OverHorizon(maximum, Y)
    const AVERAGE = OverHorizon(mean, Y)

    assign(id, k) = Assignment(id, ComponentRef(ComponentField.Pd, k))

    function path_problem(qois; backend = SumBackend(), rho = 0.9)
        R = [rho^abs(s - t) for s in 1:T, t in 1:T]
        processes = [GermProcess(id, [Normal(t, 1.0) for t in 1:T]) for id in ("a", "b")]
        assigns = [assign("a", 1), assign("b", 2)]
        model = TemporalModel(processes, assigns; time = GaussianCopula(R))
        return PPFProblem(backend, model, qois)
    end
end

@testitem "Each sample reduces its own path" setup = [PathBackend] tags = [:unit, :fast] begin
    exceeded = ViolationEvent(HIGHEST, -Inf, 11.0)
    prob = path_problem([HIGHEST, AVERAGE, exceeded])
    r = solve(prob, MonteCarlo(n = 50); rng = Xoshiro(1))

    U = rand(Xoshiro(1), germ_dim(prob.model), 50)
    paths = [vec(sum(to_physical(prob.model, u); dims = 1)) for u in eachcol(U)]

    @test qoi_samples(r, HIGHEST) == maximum.(paths)
    @test qoi_samples(r, AVERAGE) ≈ mean.(paths)
    @test qoi_samples(r, exceeded) == (maximum.(paths) .> 11.0)
    @test 0 < violation_probability(r, exceeded) < 1

    @test r.n_samples == n_converged(r) == 50
    @test r.timesteps == T
    @test r.n_solves == 50 * T
end

@testitem "The probability of a violation in the horizon is exact for independence" setup =
    [PathBackend] tags = [:unit, :fast] begin
    model = TemporalModel(
        [GermProcess("a", Normal(), T)], [assign("a", 1)]; time = IndependentCopula(T),
    )
    exceeded = ViolationEvent(HIGHEST, -Inf, 2.0)
    prob = PPFProblem(SumBackend(), model, [exceeded])
    r = solve(prob, MonteCarlo(n = 20_000); rng = Xoshiro(1))

    exact = 1 - cdf(Normal(), 2.0)^T
    @test violation_probability(r, exceeded) ≈ exact atol = 4 * standard_error(r, exceeded)
end

@testitem "A horizon of one timestep equals the snapshot model" setup = [PathBackend] tags =
    [:unit, :fast] begin
    space = GaussianCopula([1.0 0.6; 0.6 1.0])
    assigns = [assign("a", 1), assign("b", 2)]
    dists = [Normal(1.0, 0.2), Normal(3.0, 0.5)]
    snapshot = UncertaintyModel(GermVariable.(["a", "b"], dists), assigns, space)
    temporal = TemporalModel(GermProcess.(["a", "b"], dists, 1), assigns; time = nothing, space)

    method = MonteCarlo(n = 40)
    r1 = solve(PPFProblem(SumBackend(), snapshot, [Y]), method; rng = Xoshiro(2))
    r2 = solve(PPFProblem(SumBackend(), temporal, [HIGHEST]), method; rng = Xoshiro(2))

    @test r1.samples ≈ r2.samples
    @test r1.n_solves == r2.n_solves == 40
end

@testitem "A diverged timestep ends the sample" setup = [PathBackend] tags = [:unit, :fast] begin
    limit = 10.0
    prob = path_problem([HIGHEST]; backend = SumBackend(x -> sum(x) > limit))
    r = solve(prob, MonteCarlo(n = 60); rng = Xoshiro(3))

    @test 0 < length(r.failures) < 60
    @test n_converged(r) + length(r.failures) == r.n_samples
    @test maximum(qoi_samples(r, HIGHEST)) <= limit

    for f in r.failures
        path = to_physical(prob.model, f.u)
        @test f.timestep == findfirst(>(limit), vec(sum(path; dims = 1)))
        @test f.injections == path[:, f.timestep]
        @test !f.info.converged
    end

    # no power flow is spent after the diverged timestep
    @test r.n_solves == length(prob.backend.warm)
    @test r.n_solves == n_converged(r) * T + sum(f -> f.timestep, r.failures)

    run = running_estimate(r, HIGHEST)
    @test run.solves[end] == r.n_solves
    @test run.estimate[end] ≈ mean(r, HIGHEST)
    first_failure = first(r.failures).index
    before = first_failure == 1 ? 0 : run.solves[first_failure - 1]
    @test run.solves[first_failure] == before + first(r.failures).timestep
end

@testitem "A result without converged samples keeps its counts" setup = [PathBackend] tags =
    [:unit, :fast] begin
    prob = path_problem([HIGHEST]; backend = SumBackend(x -> true))
    r = solve(prob, MonteCarlo(n = 4); rng = Xoshiro(3))

    @test n_converged(r) == 0
    @test failure_rate(r) == 1
    @test r.n_solves == 4
    @test all(f -> f.timestep == 1, r.failures)
end

@testitem "Warm starts run along the horizon only" setup = [PathBackend] tags =
    [:unit, :fast] begin
    prob = path_problem([HIGHEST])
    cold = solve(prob, MonteCarlo(n = 3); rng = Xoshiro(4))
    @test !any(prob.backend.warm)

    prob = path_problem([HIGHEST])
    chained = solve(prob, MonteCarlo(n = 3); rng = Xoshiro(4), warmstart = :chain)
    @test prob.backend.warm == repeat([false; fill(true, T - 1)], 3)
    @test chained.samples == cold.samples

    # the sample after a failure starts cold too
    prob = path_problem([HIGHEST]; backend = SumBackend(x -> true))
    solve(prob, MonteCarlo(n = 3); rng = Xoshiro(4), warmstart = :chain)
    @test prob.backend.warm == fill(false, 3)

    @test_throws ":chain" solve(prob, MonteCarlo(n = 3); warmstart = :sorted)
end

@testitem "Design point methods reject a TemporalModel" setup = [PathBackend] tags =
    [:unit, :fast] begin
    using ImportanceSamplers: ImportanceSamplers

    event = ViolationEvent(HIGHEST, -Inf, 11.0)
    prob = path_problem([event])
    @test_throws "TemporalModel" solve(prob, DesignPointSampling(event))
    @test_throws "TemporalModel" solve(prob, AdaptiveDesignPointSampling(event))
end

@testitem "The other samplers run on a TemporalModel" setup = [PathBackend] tags =
    [:unit, :fast] begin
    using QuasiMonteCarlo: SobolSample, Shift

    prob = path_problem([AVERAGE])
    exact = 2 * mean(1:T)
    lhs = solve(prob, LatinHypercube(n = 256); rng = Xoshiro(1))
    sobol = solve(prob, QuasiMC(SobolSample(R = Shift(rng = Xoshiro(1))); n = 256))
    for r in (lhs, sobol)
        @test mean(r, AVERAGE) ≈ exact atol = 0.1
        @test r.n_solves == 256 * T
    end
end

@testitem "Horizons on a network do not depend on the scheduler" setup =
    [PMCase5, PathBackend] tags = [:integration, :powermodels] begin
    using OhMyThreads: DynamicScheduler

    data = pm_case5()
    v = VoltageMagnitude(5)
    lowest = OverHorizon(minimum, v)
    outside = OverHorizon(mean, ViolationEvent(v, 0.95, 1.011))

    buses = 3:5
    processes = map(buses) do bus
        mu = base_pd(data, bus)
        return GermProcess("pd$(bus)", [Normal(s * mu, 0.1 * mu) for s in (0.7, 0.9, 1.1, 1.0)])
    end
    assigns = [
        Assignment("pd$(bus)", ComponentRef(ComponentField.Pd, load_at(data, bus)))
            for bus in buses
    ]
    R = [0.9^abs(s - t) for s in 1:4, t in 1:4]
    model = TemporalModel(processes, assigns; time = GaussianCopula(R))
    prob = PPFProblem(PowerModelsBackend(data), model, [lowest, outside])

    run(; kwargs...) = solve(prob, MonteCarlo(n = 60); rng = Xoshiro(5), kwargs...)
    cold = run()
    chained = run(warmstart = :chain)

    @test failure_rate(cold) == 0
    @test cold.n_solves == 60 * 4
    @test 0 < mean(cold, outside) < 1
    @test isapprox(chained.samples, cold.samples; atol = 1.0e-6)

    @test run(scheduler = DynamicScheduler()).samples == cold.samples
    @test run(scheduler = DynamicScheduler(), warmstart = :chain).samples == chained.samples

    stored = run(scheduler = DynamicScheduler(), paths = true)
    @test stored.paths == run(paths = true).paths
    @test vec(minimum(qoi_paths(stored, v); dims = 1)) == qoi_samples(cold, lowest)

    # the first sample matches power flows solved by hand
    x = to_physical(model, rand(Xoshiro(5), germ_dim(model), 60)[:, 1])
    state = init_state(prob.backend, targets(model))
    voltages = map(1:4) do t
        set_injections!(state, prob.backend, x[:, t])
        solve!(state, prob.backend)
        return extract(state, prob.backend, v)
    end
    @test first(qoi_samples(cold, lowest)) ≈ minimum(voltages)
end

@testitem "Paths are stored on request" setup = [PathBackend] tags = [:unit, :fast] begin
    over = ViolationEvent(Y, -Inf, 9.0)
    lowest = OverHorizon(minimum, Y)
    share = OverHorizon(mean, over)
    prob = path_problem([HIGHEST, lowest, share])
    r = solve(prob, MonteCarlo(n = 30); rng = Xoshiro(6), paths = true)

    # HIGHEST and lowest read the same quantity, so it is stored once
    @test size(r.paths) == (T, 30, 2)
    @test size(qoi_paths(r, Y)) == (T, 30)

    U = rand(Xoshiro(6), germ_dim(prob.model), 30)
    x = to_physical(prob.model, U[:, 7])
    @test qoi_paths(r, Y)[:, 7] == vec(sum(x; dims = 1))

    @test maximum.(eachcol(qoi_paths(r, Y))) == qoi_samples(r, HIGHEST)
    @test minimum.(eachcol(qoi_paths(r, Y))) == qoi_samples(r, lowest)
    @test mean.(eachcol(qoi_paths(r, over))) == qoi_samples(r, share)

    # an event that was not requested follows from its quantity
    @test qoi_paths(r, ViolationEvent(Y, -Inf, 8.0)) == (qoi_paths(r, Y) .> 8.0)

    @test_throws "ask for the path of VoltageMagnitude(1)" qoi_paths(r, HIGHEST)
    @test_throws ArgumentError qoi_paths(r, VoltageMagnitude(2))
    @test occursin("paths: stored for 2 quantities", sprint(show, MIME"text/plain"(), r))

    plain = solve(prob, MonteCarlo(n = 30); rng = Xoshiro(6))
    @test plain.samples == r.samples
    @test plain.paths === nothing
    @test_throws "paths = true" qoi_paths(plain, Y)
end

@testitem "Paths leave out the diverged samples" setup = [PathBackend] tags =
    [:unit, :fast] begin
    prob = path_problem([HIGHEST]; backend = SumBackend(x -> sum(x) > 10.0))
    r = solve(prob, MonteCarlo(n = 60); rng = Xoshiro(3), paths = true)

    @test 0 < n_converged(r) < 60
    @test size(qoi_paths(r, Y)) == (T, n_converged(r))
    @test maximum.(eachcol(qoi_paths(r, Y))) == qoi_samples(r, HIGHEST)
end

@testitem "A reducing function that changes its input affects no other QoI" setup =
    [PathBackend] tags = [:unit, :fast] begin
    first_value = OverHorizon(first, Y)
    zeroed = OverHorizon(y -> sum(fill!(y, 0.0)), Y)
    r = solve(path_problem([zeroed, first_value]), MonteCarlo(n = 5); rng = Xoshiro(1), paths = true)

    @test qoi_samples(r, first_value) == qoi_paths(r, Y)[1, :]
    @test !any(iszero, qoi_paths(r, Y))
end
