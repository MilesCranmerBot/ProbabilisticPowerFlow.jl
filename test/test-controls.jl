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

@testitem "SwitchedShunt validates its steps and setpoint" tags = [:unit, :fast] begin
    c = SwitchedShunt(2; steps = [0, -1, -0.5, -1], vset = 1)
    @test c isa AbstractControl
    @test c.shunt == 2
    @test c.steps == [-1.0, -0.5, 0.0]
    @test c.vset === 1.0

    for steps in (Float64[], [0.0, Inf], [NaN])
        @test_throws "steps must be finite" SwitchedShunt(1; steps, vset = 1.0)
    end
    for vset in (0, -1, Inf, NaN)
        @test_throws "vset must be positive" SwitchedShunt(1; steps = [0.0], vset)
    end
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

@testitem "The backend accepts valid reactive limits" tags = [:integration, :powermodels] setup =
    [PMCase5] begin
    data = pm_case5()
    g = gen_at(data, 2)

    plain = PowerModelsBackend(data)
    @test isempty(plain.controls)
    @test plain.control_method === NormalMap()

    b = PowerModelsBackend(data; controls = [ReactiveLimits(g)])
    @test b.controls == [ReactiveLimits(g)]

    # equal limits fix the output
    data["gen"][string(g)]["qmin"] = data["gen"][string(g)]["qmax"]
    @test PowerModelsBackend(data; controls = [ReactiveLimits(g)]) isa PowerModelsBackend
end

@testitem "The backend rejects reactive limits it cannot honour" tags =
    [:integration, :powermodels] setup = [PMCase5] begin
    data = pm_case5()
    g = gen_at(data, 2)
    backend(data, gens...) = PowerModelsBackend(data; controls = [ReactiveLimits(i) for i in gens])

    @test_throws "does not exist" backend(data, 99)
    @test_throws "PV bus" backend(data, gen_at(data, 1))
    @test_throws "more than once" backend(data, g, g)

    for (qmin, qmax) in ((1.0, -1.0), (-Inf, 1.0), (-1.0, Inf), (NaN, 1.0))
        bad = deepcopy(data)
        bad["gen"][string(g)]["qmin"] = qmin
        bad["gen"][string(g)]["qmax"] = qmax
        @test_throws "finite qmin <= qmax" backend(bad, g)
    end

    # a second generator at the same bus
    two = deepcopy(data)
    two["gen"]["3"] = merge(deepcopy(two["gen"][string(g)]), Dict("index" => 3))
    @test_throws "generator 3 at bus 2 needs ReactiveLimits too" backend(two, g)
    @test length(backend(two, g, 3).controls) == 2

    # switched off, it needs no limits and cannot have them
    two["gen"]["3"]["gen_status"] = 0
    @test length(backend(two, g).controls) == 1
    @test_throws "inactive" backend(two, g, 3)
end

@testitem "The residual with a limit matches a PV bus with the same output and voltage" tags =
    [:integration, :powermodels] setup = [PMCase5] begin
    using ProbabilisticPowerFlow: box_slot
    ext = Base.get_extension(ProbabilisticPowerFlow, :PPFPowerModelsExt)

    # the plain power flow, with the generators at bus 2 giving q at voltage v
    function plain_residual(data, x, slot, q, v)
        data = deepcopy(data)
        data["bus"]["2"]["vm"] = v
        sys = PowerModels.build_pf_system(PowerModels.instantiate_pf_data(data))
        x = copy(x)
        x[slot] = -q
        F = similar(x)
        sys.f!(F, x, sys.p0)
        return F
    end

    function limited_residual(data, controls, x, method, q, v)
        pf_data = PowerModels.instantiate_pf_data(data)
        terms = ext.limit_terms(data, pf_data, controls, method)
        t = only(terms)
        ext.release_limited_buses!(pf_data, terms)
        sys = PowerModels.build_pf_system(pf_data)
        x = copy(x)
        x[t.slot] = t.scale * box_slot(t.qmin, t.qmax, t.vset, t.scale, 1, v, q)
        before = copy(x)
        F = similar(x)
        ext.controlled_residual(sys.f!, terms, length(x))(F, x, sys.p0)
        @test x == before
        return F
    end

    one = pm_case5()
    g = gen_at(one, 2)
    one["gen"][string(g)]["qmin"] = -0.4
    one["gen"][string(g)]["qmax"] = 0.5

    # two generators at the bus, with limits that sum to the same range
    two = deepcopy(one)
    two["gen"][string(g)]["qmin"] = -0.1
    two["gen"][string(g)]["qmax"] = 0.3
    third = Dict("index" => 3, "pg" => 0.0, "qmin" => -0.3, "qmax" => 0.2)
    two["gen"]["3"] = merge(two["gen"][string(g)], third)

    vset = one["bus"]["2"]["vm"]
    pf_data = PowerModels.instantiate_pf_data(one)
    slot = 2 * pf_data.am.bus_to_idx[2] - 1
    x = collect(1.0 .+ 0.01 .* (1:length(pf_data.x0)))

    # inside the limits, above the setpoint at qmin and below it at qmax
    for (q, v) in ((0.2, vset), (-0.4, vset + 0.05), (0.5, vset - 0.03))
        expected = plain_residual(one, x, slot, q, v)
        for method in (NormalMap(), NormalMap(scale = 1.0e-3))
            @test limited_residual(one, [ReactiveLimits(g)], x, method, q, v) ≈ expected
            both = [ReactiveLimits(g), ReactiveLimits(3)]
            @test limited_residual(two, both, x, method, q, v) ≈ expected
        end
    end
end

@testsnippet FiniteDifference begin
    function finite_difference(sys, x)
        J = zeros(length(x), length(x))
        h = 1.0e-6
        for k in eachindex(x)
            up, down = copy(x), copy(x)
            up[k] += h
            down[k] -= h
            F_up, F_down = similar(x), similar(x)
            sys.f!(F_up, up, sys.p0)
            sys.f!(F_down, down, sys.p0)
            J[:, k] = (F_up - F_down) / 2h
        end
        return J
    end
end

@testitem "The Jacobian with a limit is correct and keeps its sparsity pattern" tags =
    [:integration, :powermodels] setup = [PMCase5, FiniteDifference] begin
    using ProbabilisticPowerFlow: box_slot
    ext = Base.get_extension(ProbabilisticPowerFlow, :PPFPowerModelsExt)

    data = pm_case5()
    g = gen_at(data, 2)
    data["gen"][string(g)]["qmin"] = -0.4
    data["gen"][string(g)]["qmax"] = 0.5
    plain = PowerModels.build_pf_system(PowerModels.instantiate_pf_data(data))

    for method in (NormalMap(), NormalMap(scale = 1.0e-3))
        pf_data = PowerModels.instantiate_pf_data(data)
        terms = ext.limit_terms(data, pf_data, [ReactiveLimits(g)], method)
        t = only(terms)
        ext.release_limited_buses!(pf_data, terms)
        sys = ext.controlled_system(PowerModels.build_pf_system(pf_data), terms)
        x = collect(1.0 .+ 0.01 .* (1:length(sys.x0)))

        # one matrix for all points, as in a solve where the generator reaches a limit
        J = copy(sys.jac_prototype)

        # inside the limits, past qmin, past qmax and back inside
        points = ((0.2, t.vset), (-0.4, t.vset + 0.05), (0.5, t.vset - 0.03), (0.2, t.vset))
        for (q, v) in points
            x[t.slot] = t.scale * box_slot(t.qmin, t.qmax, t.vset, t.scale, 1, v, q)
            sys.j!(J, x, sys.p0)
            @test Matrix(J) ≈ finite_difference(sys, x) rtol = 1.0e-7
            @test J.colptr == plain.jac_prototype.colptr
            @test J.rowval == plain.jac_prototype.rowval
        end
    end
end

@testsnippet LimitedCase5 begin
    # case5 with the reactive limits of the generator at bus 2
    function limited_case5(qmin, qmax)
        data = pm_case5()
        gen = data["gen"][string(gen_at(data, 2))]
        gen["qmin"], gen["qmax"] = qmin, qmax
        return data
    end

    limits(data) = [ReactiveLimits(gen_at(data, 2))]

    function solved(b::PowerModelsBackend, refs = ComponentRef[], x = Float64[]; kwargs...)
        state = init_state(b, refs)
        set_injections!(state, b, x)
        info = solve!(state, b; kwargs...)
        @test info.converged
        return state
    end

    # all voltages and one branch flow
    function values_of(state, b)
        voltages = [extract(state, b, q(i)) for q in (VoltageMagnitude, VoltageAngle), i in 1:5]
        return [vec(voltages); extract(state, b, BranchReactivePower(2, 3))]
    end

    solution(b, args...; kwargs...) = values_of(solved(b, args...; kwargs...), b)

    # the reference: the generator at bus 2 as a load that takes -q
    function fixed_output(data, q)
        data = deepcopy(data)
        gen = data["gen"][string(gen_at(data, 2))]
        load = data["load"][string(load_at(data, 2))]
        gen["gen_status"] = 0
        load["pd"] -= gen["pg"]
        load["qd"] -= q
        data["bus"]["2"]["bus_type"] = 1
        return PowerModelsBackend(data)
    end
end

@testitem "A generator at its limit matches a fixed output" tags = [:integration, :powermodels] setup =
    [PMCase5, LimitedCase5] begin
    using NonlinearSolve: LiFukushimaLineSearch, NewtonRaphson
    vset = pm_case5()["bus"]["2"]["vm"]

    # holding the setpoint takes an output of 0.15. The last case has equal limits.
    for (qmin, qmax, q) in ((0.3, 1.0, 0.3), (-1.0, -0.2, -0.2), (-0.5, -0.5, -0.5))
        data = limited_case5(qmin, qmax)
        expected = solution(fixed_output(data, q))

        # a scale of 1 is far above the default and needs the line search of NativeNewton
        native = PowerModels.NativeNewton()
        solvers = (
            (native, nothing), (native, 1.0e-3), (native, 1.0),
            (NewtonRaphson(), nothing), (NewtonRaphson(), 1.0e-3),
            (NewtonRaphson(linesearch = LiFukushimaLineSearch()), nothing),
        )
        for (alg, scale) in solvers
            b = PowerModelsBackend(
                data;
                alg,
                controls = limits(data),
                control_method = NormalMap(; scale),
            )
            @test solution(b) ≈ expected atol = 1.0e-7
        end

        # too much reactive power raises the voltage and too little lowers it
        b = PowerModelsBackend(data; controls = limits(data))
        v = extract(solved(b), b, VoltageMagnitude(2))
        if q > 0.15
            @test v > vset
        else
            @test v < vset
        end
    end
end

@testitem "A limit that is not reached changes nothing" tags = [:integration, :powermodels] setup =
    [PMCase5, LimitedCase5] begin
    data = limited_case5(-1.0, 1.0)
    limited = PowerModelsBackend(data; controls = limits(data))
    @test solution(limited) ≈ solution(PowerModelsBackend(data)) atol = 1.0e-8
end

@testitem "Reactive load can be sampled at a limited bus" tags = [:integration, :powermodels] setup =
    [PMCase5, LimitedCase5] begin
    data = limited_case5(-0.3, 0.5)
    b = PowerModelsBackend(data; controls = limits(data))
    load = load_at(data, 2)
    refs = [ComponentRef(ComponentField.Qd, load)]

    # the generator is inside its limits at -0.2 and at qmax at 1.0
    for qd in (-0.2, 1.0)
        changed = deepcopy(data)
        changed["load"][string(load)]["qd"] = qd
        expected = solution(PowerModelsBackend(changed; controls = limits(changed)))
        @test solution(b, refs, [qd]) ≈ expected atol = 1.0e-7
    end
    @test_throws "ReactiveLimits" init_state(PowerModelsBackend(data), refs)
end

@testitem "A warm start across a limit gives the cold solution" tags =
    [:integration, :powermodels] setup = [PMCase5, LimitedCase5] begin
    data = limited_case5(-0.3, 0.5)
    b = PowerModelsBackend(data; controls = limits(data))
    refs = [ComponentRef(ComponentField.Qd, load_at(data, 2))]

    for (from, to) in ((-0.2, 1.0), (1.0, -0.2))
        warmstart = solved(b, refs, [from])
        @test solution(b, refs, [to]; warmstart) ≈ solution(b, refs, [to]) atol = 1.0e-7
    end
end

@testitem "GeneratorReactivePower reads the output of a limited generator" tags =
    [:integration, :powermodels] setup = [PMCase5, LimitedCase5] begin
    function output(data, gens, g)
        b = PowerModelsBackend(data; controls = [ReactiveLimits(i) for i in gens])
        return extract(solved(b), b, GeneratorReactivePower(g))
    end
    g = gen_at(pm_case5(), 2)

    # inside its limits it agrees with the power flow of PowerModels
    data = limited_case5(-1.0, 1.0)
    q = PowerModels.compute_ac_pf(data)["solution"]["gen"][string(g)]["qg"]
    @test output(data, [g], g) ≈ q atol = 1.0e-8

    # at a limit it is exactly the limit
    @test output(limited_case5(0.3, 1.0), [g], g) == 0.3
    @test output(limited_case5(-1.0, 0.1), [g], g) == 0.1
    @test output(limited_case5(-0.5, -0.5), [g], g) == -0.5

    # two generators at the bus use the same fraction of their range
    third = Dict("index" => 3, "pg" => 0.0, "qmin" => -0.2, "qmax" => 0.6)
    data["gen"]["3"] = merge(data["gen"][string(g)], third)
    q2, q3 = output(data, [g, 3], g), output(data, [g, 3], 3)
    @test q2 + q3 ≈ q atol = 1.0e-8
    @test (q2 + 1.0) / 2.0 ≈ (q3 + 0.2) / 0.8

    plain = PowerModelsBackend(data)
    @test_throws "needs ReactiveLimits" extract(solved(plain), plain, GeneratorReactivePower(g))
end

@testitem "Monte Carlo estimates how often a generator is at its limit" tags =
    [:integration, :powermodels] setup = [PMCase5, LimitedCase5] begin
    using Distributions: Uniform
    using Random: Xoshiro

    # The output is 0.05 plus the load at the bus while the voltage is at its setpoint. A
    # uniform load on [0, 1] then exceeds qmax = 0.75 with probability 0.3.
    data = limited_case5(-1.0, 0.75)
    b = PowerModelsBackend(data; controls = limits(data))
    germ = [GermVariable("q", Uniform(0, 1))]
    load = ComponentRef(ComponentField.Qd, load_at(data, 2))
    model = UncertaintyModel(germ, [Assignment("q", load)])
    output = GeneratorReactivePower(gen_at(data, 2))
    prob = PPFProblem(b, model, [output, VoltageMagnitude(2)])

    r = solve(prob, LatinHypercube(n = 1000); rng = Xoshiro(1))
    at_limit = qoi_samples(r, output) .== 0.75
    @test isempty(r.failures)
    @test count(at_limit) / 1000 ≈ 0.3 atol = 0.002
    @test all(qoi_samples(r, VoltageMagnitude(2))[at_limit] .< 1.04)

    chained = solve(prob, LatinHypercube(n = 1000); rng = Xoshiro(1), warmstart = :chain)
    @test chained.samples ≈ r.samples atol = 1.0e-7
end

@testitem "The backend rejects switched shunts it cannot honour" tags = [:integration, :powermodels] setup =
    [PMCase5] begin
    data = pm_case5()
    shunt_at(bus, id) = Dict{String, Any}(
        "index" => id, "shunt_bus" => bus, "gs" => 0.0, "bs" => 0.0, "status" => 1,
    )
    data["shunt"] = Dict{String, Any}("1" => shunt_at(4, 1), "2" => shunt_at(5, 2))
    backend(data, ids...) = PowerModelsBackend(
        data;
        controls = [SwitchedShunt(i; steps = [-0.5, 0.0], vset = 1.0) for i in ids],
    )

    b = backend(data, 1, 2)
    @test length(b.controls) == 2

    @test_throws "does not exist" backend(data, 3)
    @test_throws "more than one SwitchedShunt" backend(data, 1, 1)

    # PV and slack buses already hold their voltage
    for bus in (1, 2)
        moved = deepcopy(data)
        moved["shunt"]["1"]["shunt_bus"] = bus
        @test_throws "PQ bus" backend(moved, 1)
    end

    data["shunt"]["2"]["shunt_bus"] = 4
    @test_throws "bus 4 has more than one SwitchedShunt" backend(data, 1, 2)

    data["shunt"]["2"]["status"] = 0
    @test_throws "inactive" backend(data, 2)
    delete!(data, "shunt")
    @test_throws "does not exist" backend(data, 1)
end

@testsnippet ShuntCase5 begin
    # case5 with a shunt of susceptance bs at bus 4
    function shunt_case5(bs)
        data = pm_case5()
        shunt = Dict("index" => 1, "shunt_bus" => 4, "gs" => 0.1, "bs" => bs, "status" => 1)
        data["shunt"]["1"] = Dict{String, Any}(shunt)
        return data
    end
end

@testitem "The residual with a switched shunt matches a fixed shunt" tags =
    [:integration, :powermodels] setup = [PMCase5, ShuntCase5] begin
    using ProbabilisticPowerFlow: box_slot
    ext = Base.get_extension(ProbabilisticPowerFlow, :PPFPowerModelsExt)
    controls = [SwitchedShunt(1; steps = [-0.5, 0.0, 0.8], vset = 1.01)]

    # between the ends, above the setpoint at the lowest step and below it at the highest
    for (b, v) in ((0.3, 1.01), (-0.5, 1.06), (0.8, 0.97)), scale in (nothing, 1.0e-3)
        fixed = PowerModels.build_pf_system(PowerModels.instantiate_pf_data(shunt_case5(b)))

        # the susceptance of 0.7 in the network data has to be ignored
        data = shunt_case5(0.7)
        ext.remove_switched_susceptance!(data, controls)
        pf_data = PowerModels.instantiate_pf_data(data)
        t = only(ext.shunt_terms(data, pf_data, controls, NormalMap(; scale)))
        sys = ext.controlled_system(PowerModels.build_pf_system(pf_data), [t])

        x = collect(1.0 .+ 0.01 .* (1:length(sys.x0)))
        z = copy(x)
        x[t.slot] = v
        z[t.slot] = t.scale * box_slot(t.bmin, t.bmax, t.vset, t.scale, 1, v, b)
        expected, actual = similar(x), similar(x)
        fixed.f!(expected, x, fixed.p0)
        sys.f!(actual, z, sys.p0)
        @test actual ≈ expected
    end
end

@testitem "The Jacobian with a switched shunt and a limit is correct" tags =
    [:integration, :powermodels] setup = [PMCase5, ShuntCase5, FiniteDifference] begin
    using ProbabilisticPowerFlow: box_slot
    ext = Base.get_extension(ProbabilisticPowerFlow, :PPFPowerModelsExt)

    data = shunt_case5(0.0)
    plain = PowerModels.build_pf_system(PowerModels.instantiate_pf_data(data))
    g = gen_at(data, 2)
    data["gen"][string(g)]["qmin"], data["gen"][string(g)]["qmax"] = -0.4, 0.5
    controls = [ReactiveLimits(g), SwitchedShunt(1; steps = [-0.5, 0.0, 0.8], vset = 1.01)]

    pf_data = PowerModels.instantiate_pf_data(data)
    limit = only(ext.limit_terms(data, pf_data, controls, NormalMap()))
    shunt = only(ext.shunt_terms(data, pf_data, controls, NormalMap()))
    terms = ext.ControlTerm[limit, shunt]
    ext.release_limited_buses!(pf_data, [limit])
    sys = ext.controlled_system(PowerModels.build_pf_system(pf_data), terms)

    x = collect(1.0 .+ 0.01 .* (1:length(sys.x0)))
    J = copy(sys.jac_prototype)
    set!(t, u, v) =
        x[t.slot] = t.scale * box_slot(ext.box(t)..., t.vset, t.scale, 1, v, u)

    # both devices inside their range, then at each end
    for (q, vq) in ((0.2, limit.vset), (-0.4, 1.08), (0.5, 1.0)),
            (b, vb) in ((0.3, 1.01), (-0.5, 1.06), (0.8, 0.97))

        set!(limit, q, vq)
        set!(shunt, b, vb)
        sys.j!(J, x, sys.p0)
        @test Matrix(J) ≈ finite_difference(sys, x) rtol = 1.0e-7
        @test J.colptr == plain.jac_prototype.colptr
        @test J.rowval == plain.jac_prototype.rowval
    end
end

@testitem "A switched shunt ends on the nearest step" tags = [:integration, :powermodels] setup =
    [PMCase5, LimitedCase5, ShuntCase5] begin
    using NonlinearSolve: TrustRegion
    steps = [-0.5, -0.2, 0.0, 0.3, 0.4]

    # The susceptance that holds vset at bus 4, from a generator that holds it there
    function needed_susceptance(vset)
        data = shunt_case5(0.0)
        gen = Dict("index" => 3, "gen_bus" => 4, "pg" => 0.0, "qg" => 0.0)
        data["gen"]["3"] = merge(data["gen"]["1"], gen)
        data["bus"]["4"]["bus_type"] = 2
        data["bus"]["4"]["vm"] = vset
        return PowerModels.compute_ac_pf(data)["solution"]["gen"]["3"]["qg"] / vset^2
    end

    # reached inside the range, and out of reach at both ends
    for vset in (1.0, 1.01, 1.02, 1.025, 0.9, 1.1)
        needed = needed_susceptance(vset)
        step = argmin(s -> abs(s - needed), steps)
        expected = solution(PowerModelsBackend(shunt_case5(step)))

        for alg in (PowerModels.NativeNewton(), TrustRegion())
            # the susceptance of 0.7 in the network data is ignored
            controls = [SwitchedShunt(1; steps, vset)]
            b = PowerModelsBackend(shunt_case5(0.7); controls, alg)
            state = solved(b)
            @test extract(state, b, ShuntSusceptance(1)) == step
            @test values_of(state, b) ≈ expected atol = 1.0e-7
        end
    end

    # a shunt that is not switched keeps its own susceptance
    plain = PowerModelsBackend(shunt_case5(0.7))
    @test extract(solved(plain), plain, ShuntSusceptance(1)) == 0.7
    @test_throws "does not exist" extract(solved(plain), plain, ShuntSusceptance(2))
end

@testitem "A switched shunt works next to a generator at its limit" tags =
    [:integration, :powermodels] setup = [PMCase5, LimitedCase5, ShuntCase5] begin
    steps = [0.0, 0.2, 0.4]
    function limited(bs)
        data = shunt_case5(bs)
        gen = data["gen"][string(gen_at(data, 2))]
        gen["qmin"], gen["qmax"] = -0.3, 0.0
        return data
    end
    data = limited(0.0)
    g = gen_at(data, 2)
    controls = [ReactiveLimits(g), SwitchedShunt(1; steps, vset = 1.02)]
    b = PowerModelsBackend(data; controls)
    state = solved(b)
    step = extract(state, b, ShuntSusceptance(1))
    @test step in steps

    fixed = limited(step)
    expected = solution(PowerModelsBackend(fixed; controls = [ReactiveLimits(g)]))
    @test values_of(state, b) ≈ expected atol = 1.0e-7
end

@testitem "Switched shunts give the same samples for any warm start and scheduler" tags =
    [:integration, :powermodels] setup = [PMCase5, LimitedCase5, ShuntCase5] begin
    using Distributions: Uniform
    using OhMyThreads: DynamicScheduler
    using Random: Xoshiro

    data = shunt_case5(0.0)
    controls = [SwitchedShunt(1; steps = [-0.4, -0.2, 0.0, 0.2, 0.4], vset = 1.01)]
    b = PowerModelsBackend(data; controls)
    load = ComponentRef(ComponentField.Pd, load_at(data, 5))
    model = UncertaintyModel([GermVariable("p", Uniform(0, 2))], [Assignment("p", load)])
    prob = PPFProblem(b, model, [ShuntSusceptance(1), VoltageMagnitude(4)])
    run(; kwargs...) = solve(prob, MonteCarlo(n = 300); rng = Xoshiro(1), kwargs...)

    cold = run()
    @test isempty(cold.failures)
    @test length(unique(qoi_samples(cold, ShuntSusceptance(1)))) >= 3
    @test run(scheduler = DynamicScheduler()).samples == cold.samples
    @test run(warmstart = :chain).samples ≈ cold.samples atol = 1.0e-7

    # a state is usable again after a solve that diverges
    state = init_state(b, [load])
    set_injections!(state, b, [50.0])
    @test !solve!(state, b).converged
    set_injections!(state, b, [0.6])
    @test solve!(state, b).converged
    @test values_of(state, b) ≈ solution(b, [load], [0.6]) atol = 1.0e-7
end

# Starting at the setpoint makes most solves fail on a network with a stiff bus
@testitem "A shunt bus starts at the same voltage as without the control" tags =
    [:integration, :powermodels] setup = [PMCase5, ShuntCase5] begin
    ext = Base.get_extension(ProbabilisticPowerFlow, :PPFPowerModelsExt)
    data = shunt_case5(0.0)
    plain = init_state(PowerModelsBackend(data), ComponentRef[])

    for vset in (0.9, 1.0, 1.08), steps in ([-1.0, 0.0], [0.0, 0.5], [0.2, 0.4])
        controls = [SwitchedShunt(1; steps, vset)]
        state = init_state(PowerModelsBackend(data; controls), ComponentRef[])
        start = ext.slot_voltages!(similar(state.cold_start), state.cold_start, state.terms)
        @test start ≈ plain.cold_start
    end
end
