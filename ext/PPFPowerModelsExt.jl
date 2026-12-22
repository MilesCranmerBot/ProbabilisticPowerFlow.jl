module PPFPowerModelsExt

import PowerModels as PM
using PowerModels.SparseArrays: nonzeros, nzrange
import ProbabilisticPowerFlow as PPF
import ProbabilisticPowerFlow:
    ComponentRef,
    ComponentField,
    SolveInfo,
    VoltageMagnitude,
    VoltageAngle,
    BranchActivePower,
    BranchReactivePower,
    GeneratorReactivePower,
    ShuntSusceptance,
    PowerModelsBackend,
    AbstractControl,
    AbstractControlMethod,
    ReactiveLimits,
    SwitchedShunt,
    NormalMap

is_pq_bus(t::Integer) = t == 1
is_pv_bus(t::Integer) = t == 2
is_slack_bus(t::Integer) = t == 3
is_pv_bus(bus::AbstractDict) = is_pv_bus(bus["bus_type"]::Int)
is_slack_bus(bus::AbstractDict) = is_slack_bus(bus["bus_type"]::Int)

function PPF.PowerModelsBackend(
        data::AbstractDict;
        alg = PM.NativeNewton(),
        solver_kwargs::NamedTuple = (;),
        controls::AbstractVector{<:AbstractControl} = AbstractControl[],
        control_method::AbstractControlMethod = NormalMap(),
    )
    for table in ("bus", "load", "gen", "branch")
        haskey(data, table) || throw(
            ArgumentError(
                "expected a PowerModels network data dictionary, missing table " *
                    "$(repr(table))",
            ),
        )
    end

    get(data, "per_unit", false) == true ||
        throw(ArgumentError("PowerModels data must be in per-unit"))
    get(data, "multinetwork", false) == false ||
        throw(ArgumentError("multinetwork data is not supported"))

    # More informative error than the error from calc_bus_injection
    for table in ("dcline", "switch")
        isempty(get(data, table, Dict{String, Any}())) || throw(
            ArgumentError(
                "networks with a non-empty $(repr(table)) table are not supported by " *
                    "the native PowerModels power flow",
            ),
        )
    end

    n_ref = count(is_slack_bus, values(data["bus"]))
    n_ref >= 1 || throw(ArgumentError("at least one reference bus is required"))

    gen_buses = Set(g["gen_bus"] for g in values(data["gen"]) if g["gen_status"] != 0)
    for bus in values(data["bus"])
        if (is_pv_bus(bus) || is_slack_bus(bus)) && !(bus["index"] in gen_buses)
            throw(
                ArgumentError(
                    "bus $(bus["index"]) has bus_type $(bus["bus_type"]) but no active " *
                        "generator",
                ),
            )
        end
    end

    check_controls(data, controls)

    # Look up branch quantitys of interest by bus pair, and record ambiguous pairs
    branch_lookup = Dict{Tuple{Int, Int}, Tuple{String, Bool}}()
    ambiguous_pairs = Set{Tuple{Int, Int}}()
    for (id, br) in data["branch"]
        br["br_status"] == 0 && continue
        f = br["f_bus"]::Int
        t = br["t_bus"]::Int
        for (key, at_from) in (((f, t), true), ((t, f), false))
            if haskey(branch_lookup, key)
                push!(ambiguous_pairs, key)
            else
                branch_lookup[key] = (String(id), at_from)
            end
        end
    end

    work = Dict{String, Any}(k => v for (k, v) in deepcopy(data))
    return PowerModelsBackend(
        work,
        alg,
        solver_kwargs,
        collect(AbstractControl, controls),
        control_method,
        branch_lookup,
        ambiguous_pairs,
    )
end

# Checks each control on its own, then the rules between controls.
function check_controls(data::AbstractDict, controls)
    for c in controls
        check_control(data, c)
    end
    if !allunique(controls)
        throw(ArgumentError("a control is listed more than once in $(controls)"))
    end
    check_limited_buses(data, controls)
    return check_shunt_buses(data, controls)
end

function check_control(data::AbstractDict, c::ReactiveLimits)
    gen = get(data["gen"], string(c.gen), nothing)
    if gen === nothing
        throw(ArgumentError("$(c) refers to a generator that does not exist"))
    end
    if gen["gen_status"] == 0
        throw(ArgumentError("$(c) refers to a generator that is inactive"))
    end
    bus = gen["gen_bus"]
    if !is_pv_bus(data["bus"][string(bus)])
        throw(ArgumentError("$(c) needs a generator at a PV bus, bus $(bus) is not one"))
    end
    qmin, qmax = gen["qmin"], gen["qmax"]
    if !(-Inf < qmin <= qmax < Inf)
        throw(ArgumentError("$(c) needs finite qmin <= qmax, got $(qmin) and $(qmax)"))
    end
    return nothing
end

function check_control(data::AbstractDict, c::SwitchedShunt)
    shunt = get(get(data, "shunt", Dict{String, Any}()), string(c.shunt), nothing)
    if shunt === nothing
        throw(ArgumentError("$(c) refers to a shunt that does not exist"))
    end
    if shunt["status"] == 0
        throw(ArgumentError("$(c) refers to a shunt that is inactive"))
    end
    bus = shunt["shunt_bus"]
    if !is_pq_bus(data["bus"][string(bus)]["bus_type"])
        throw(ArgumentError("$(c) needs a shunt at a PQ bus, bus $(bus) is not one"))
    end
    return nothing
end

# Checks that no bus has two switched shunts. Both would hold the same voltage, and nothing
# would decide how they share the work.
function check_shunt_buses(data::AbstractDict, controls)
    buses = [
        data["shunt"][string(c.shunt)]["shunt_bus"] for c in controls if c isa SwitchedShunt
    ]
    for bus in unique(buses)
        if count(==(bus), buses) > 1
            throw(ArgumentError("bus $(bus) has more than one SwitchedShunt"))
        end
    end
    return nothing
end

# Checks that at each bus either all active generators have ReactiveLimits or none do.
#
# Example: generators 2 and 3 are both at bus 5, and only 2 has limits. When 2 reaches its
# limit, 3 supplies the rest without a limit and still holds the voltage. The limit of 2 then
# never changes the voltage, so this is an error that asks for limits on 3 too.
function check_limited_buses(data::AbstractDict, controls)
    limited = Set(c.gen for c in controls if c isa ReactiveLimits)
    buses = Set(data["gen"][string(id)]["gen_bus"] for id in limited)
    for (id, gen) in data["gen"]
        if gen["gen_status"] != 0 && gen["gen_bus"] in buses && !(parse(Int, id) in limited)
            throw(
                ArgumentError(
                    "generator $(id) at bus $(gen["gen_bus"]) needs ReactiveLimits too, " *
                        "because another generator at that bus has them",
                ),
            )
        end
    end
    return nothing
end

# direct dispatch on case string
PPF.PowerModelsBackend(filename::AbstractString; kwargs...) =
    PPF.PowerModelsBackend(PM.parse_file(filename); kwargs...)

# One bus whose generators have reactive limits. Their limits are summed, because the bus has
# one voltage. `slot` is the position in the solver vector x of the first unknown of the bus.
#
# That unknown is z = scale * s, with s the unknown of box_map. Past a limit s runs into the
# hundreds while z changes by as much as the voltage, so z suits the step limit of the solver.
struct LimitTerm
    slot::Int
    qmin::Float64
    qmax::Float64
    vset::Float64
    scale::Float64
end

# One bus with a switched shunt, between its lowest and highest susceptance. The unknown in
# `slot` is z = scale * s, as in LimitTerm. With bmin == bmax the shunt is fixed at one step.
struct ShuntTerm
    id::Int
    steps::Vector{Float64}
    slot::Int
    bmin::Float64
    bmax::Float64
    vset::Float64
    scale::Float64
end

const ControlTerm = Union{LimitTerm, ShuntTerm}

box(t::LimitTerm) = (t.qmin, t.qmax)
box(t::ShuntTerm) = (t.bmin, t.bmax)

# The device value u and voltage v of the bus, with their derivatives in s. The device value
# is the reactive output of the generators or the susceptance of the shunt.
term_values(t::ControlTerm, x) =
    PPF.box_map(box(t)..., t.vset, t.scale, 1, x[t.slot] / t.scale)

# The reactive power the device delivers to its bus, and its derivative in s. A shunt delivers
# u v^2, so it also changes with the voltage.
reactive_power(::LimitTerm, u, du, v, dv) = u, du
reactive_power(::ShuntTerm, u, du, v, dv) = u * v^2, du * v^2 + 2u * v * dv

# The default scale is the inverse of the susceptance of the bus, which is about how much its
# voltage changes per unit of reactive power.
function term_scale(pf_data, i, method::NormalMap)
    if method.scale === nothing
        return 1 / abs(imag(pf_data.am.matrix[i, i]))
    end
    return method.scale
end

# One term per limited bus.
function limit_terms(data, pf_data, controls, method)
    gens = [data["gen"][string(c.gen)] for c in controls if c isa ReactiveLimits]
    terms = LimitTerm[]
    for bus in unique(gen["gen_bus"] for gen in gens)
        at_bus = [gen for gen in gens if gen["gen_bus"] == bus]
        i = pf_data.am.bus_to_idx[bus]
        qmin = sum(gen["qmin"] for gen in at_bus)
        qmax = sum(gen["qmax"] for gen in at_bus)
        vset = data["bus"][string(bus)]["vm"]
        push!(terms, LimitTerm(2i - 1, qmin, qmax, vset, term_scale(pf_data, i, method)))
    end
    return terms
end

# PowerModels puts shunts in its admittance matrix. The term of a switched shunt replaces that,
# so its own susceptance is removed. This has to happen before instantiate_pf_data.
function remove_switched_susceptance!(data, controls)
    for c in controls
        if c isa SwitchedShunt
            data["shunt"][string(c.shunt)]["bs"] = 0.0
        end
    end
    return data
end

# One term per switched shunt.
function shunt_terms(data, pf_data, controls, method)
    terms = ShuntTerm[]
    for c in controls
        if c isa SwitchedShunt
            i = pf_data.am.bus_to_idx[data["shunt"][string(c.shunt)]["shunt_bus"]]
            scale = term_scale(pf_data, i, method)
            bmin, bmax = extrema(c.steps)
            push!(terms, ShuntTerm(c.shunt, c.steps, 2i - 1, bmin, bmax, c.vset, scale))
        end
    end
    return terms
end

with_range(t::ShuntTerm, bmin, bmax) =
    ShuntTerm(t.id, t.steps, t.slot, bmin, bmax, t.vset, t.scale)

# Gives each switched shunt its full range again, for the first solve of a sample. The wrapped
# system reads the same vector `terms`, so it sees the change.
function release_steps!(terms)
    for (k, t) in enumerate(terms)
        if t isa ShuntTerm
            terms[k] = with_range(t, extrema(t.steps)...)
        end
    end
    return terms
end

# Fixes each switched shunt at the step nearest to its susceptance in the solution x. Returns
# whether that moved any shunt, in which case x is no longer a solution.
function fix_steps!(terms, x)
    moved = false
    for (k, t) in enumerate(terms)
        if t isa ShuntTerm
            b = term_values(t, x)[1]
            step = argmin(s -> abs(s - b), t.steps)
            terms[k] = with_range(t, step, step)
            moved = moved || step != b
        end
    end
    return moved
end

# PowerModels then reads a voltage from x at the limited buses. The network data keeps its
# bus types. This has to happen after instantiate_pf_data, which rejects generators at a PQ
# bus, and before build_pf_system.
function release_limited_buses!(pf_data, terms)
    for t in terms
        pf_data.bus_type_idx[(t.slot + 1) ÷ 2] = 1
    end
    return pf_data
end

# A limited bus starts at its setpoint, like a PV bus, with the reactive output in the network
# data or the nearest limit.
function start_value(t::LimitTerm, x0, pf_data)
    bus = pf_data.am.idx_to_bus[(t.slot + 1) ÷ 2]
    q = sum(gen["qg"] for gen in pf_data.bus_gens[bus])
    return clamp(q, t.qmin, t.qmax)
end

# A shunt bus starts at the voltage it would have without the control, like the load buses
# around it. Starting at the setpoint instead gives a large mismatch at a stiff bus, from which
# the solver can fail or end at a solution with a very low voltage.
start_value(t::ShuntTerm, x0, pf_data) =
    PPF.box_slot(t.bmin, t.bmax, t.vset, t.scale, 1, x0[t.slot], clamp(0.0, t.bmin, t.bmax))

function start_slots!(x0, pf_data, terms)
    for t in terms
        x0[t.slot] = t.scale * start_value(t, x0, pf_data)
    end
    return x0
end

# Copies x to v and replaces the unknown of each controlled bus by its voltage.
function slot_voltages!(v, x, terms)
    copyto!(v, x)
    for t in terms
        v[t.slot] = term_values(t, x)[3]
    end
    return v
end

# PowerModels sees a controlled bus as a plain load bus, so the reactive power of the device is
# subtracted here from the reactive balance, which is the row after the slot.
function add_control_residual!(F, x, terms)
    for t in terms
        q, _ = reactive_power(t, term_values(t, x)...)
        F[t.slot + 1] -= q
    end
    return F
end

# Wraps the residual f! of PowerModels, which itself stays as it is.
function controlled_residual(f!, terms, n)
    v = Vector{Float64}(undef, n)
    return function (F, x, p)
        f!(F, slot_voltages!(v, x, terms), p)
        add_control_residual!(F, x, terms)
        return nothing
    end
end

# Corrects the column of each controlled bus. PowerModels fills it with derivatives in the
# voltage, so the chain rule multiplies it by dv/dz. The reactive power q of the device adds
# -dq/dz to the reactive balance of the bus. Dividing by the scale turns ds into dz.
#
# A factor of zero is stored as a zero. The sparsity pattern stays the same when a device
# reaches a limit.
function add_control_jacobian!(J, x, terms)
    for t in terms
        u, du, v, dv = term_values(t, x)
        _, dq = reactive_power(t, u, du, v, dv)
        nonzeros(J)[nzrange(J, t.slot)] .*= dv / t.scale
        J[t.slot + 1, t.slot] -= dq / t.scale
    end
    return J
end

# Wraps the Jacobian j! of PowerModels in the same way as the residual.
function controlled_jacobian(j!, terms, n)
    v = Vector{Float64}(undef, n)
    return function (J, x, p)
        j!(J, slot_voltages!(v, x, terms), p)
        add_control_jacobian!(J, x, terms)
        return nothing
    end
end

# The system that the solver sees. It has the size and sparsity pattern of the one without
# controls.
function controlled_system(sys, terms)
    n = length(sys.x0)
    return PM.PowerFlowSystem(
        controlled_residual(sys.f!, terms, n),
        controlled_jacobian(sys.j!, terms, n),
        sys.x0,
        sys.p0,
        sys.jac_prototype,
    )
end

"""
    PMState

Mutable solver state of a [`PowerModelsBackend`](@ref).
"""
mutable struct PMState{S, C, D}
    data::Dict{String, Any}
    sys::S
    cache::C
    pf_data::D
    net_base::Vector{Float64}
    cold_start::Vector{Float64}
    slot_rows::Vector{Tuple{Int, Bool, Float64}}
    terms::Vector{ControlTerm}
    solved::Bool
    flows::Union{Nothing, Dict{String, Any}}
    last_solution::Vector{Float64}
    has_solution::Bool
end

function slot_sign(field::ComponentField.T)
    is_p = field !== ComponentField.Qd
    sign = field === ComponentField.Pg ? -1.0 : 1.0
    return is_p, sign
end

function resolve_slot(work::Dict{String, Any}, ref::ComponentRef, limited_buses)
    if ref.field === ComponentField.Pd || ref.field === ComponentField.Qd
        table, buskey, statuskey = "load", "load_bus", "status"
    elseif ref.field === ComponentField.Pg
        table, buskey, statuskey = "gen", "gen_bus", "gen_status"
    else
        throw(
            ArgumentError(
                "unsupported component reference $(ref). The PowerModels backend can " *
                    "only assign quantities carried by the solver's parameter vector, " *
                    "which are Pd and Qd on loads and Pg on generators. A voltage setpoint " *
                    "is compiled into the residual function and reactive generation is " *
                    "solved for, so neither can be written per sample.",
            ),
        )
    end

    comp = get(work[table], string(ref.id), nothing)
    comp === nothing && throw(
        ArgumentError("component id $(ref.id) does not exist in the $(repr(table)) table"),
    )
    comp[statuskey] == 0 && throw(
        ArgumentError(
            "component id $(ref.id) in table $(repr(table)) is inactive. An injection " *
                "assigned to it would be silently ignored.",
        ),
    )

    busid = comp[buskey]::Int
    bus = work["bus"]["$(busid)"]
    is_slack_bus(bus) && throw(
        ArgumentError(
            "cannot assign an injection at the slack bus $(busid). The slack balances " *
                "the network, so the value would be silently ignored.",
        ),
    )
    if ref.field === ComponentField.Qd && is_pv_bus(bus) && !(busid in limited_buses)
        throw(
            ArgumentError(
                "cannot assign reactive load at PV bus $(busid). The voltage setpoint " *
                    "absorbs it, so the value would be silently ignored. It is " *
                    "allowed when the generators at the bus have ReactiveLimits.",
            ),
        )
    end
    return busid, Float64(comp[field_key(ref.field)])
end

# the data dictionary key each assignable field is stored under
field_key(f::ComponentField.T) =
    f === ComponentField.Pd ? "pd" : f === ComponentField.Qd ? "qd" : "pg"

# Maps each assignment to its slot in the solver's parameter vector: the internal bus
# index, whether it is active or reactive, and its sign. Also returns each assigned
# component's original value, which fixed_injections needs.
function map_slots(work, pf_data, refs, limits)
    limited_buses = Set(pf_data.am.idx_to_bus[(t.slot + 1) ÷ 2] for t in limits)
    slot_rows = Vector{Tuple{Int, Bool, Float64}}(undef, length(refs))
    originals = Vector{Float64}(undef, length(refs))
    for (j, ref) in enumerate(refs)
        busid, originals[j] = resolve_slot(work, ref, limited_buses)
        is_p, sign = slot_sign(ref.field)
        slot_rows[j] = (pf_data.am.bus_to_idx[busid], is_p, sign)
    end
    return slot_rows, originals
end

# PowerModels builds sys.p0 from the network file, so every bus total already includes the
# original value of each assigned component. set_injections! adds the sampled values on
# top, so the originals are subtracted here once to avoid counting them twice. What is
# left is the fixed injection at each bus.
function fixed_injections(p0, slot_rows, originals)
    net_base = copy(p0)
    for ((row, is_p, sign), original) in zip(slot_rows, originals)
        if is_p
            net_base[2row - 1] -= sign * original
        else
            net_base[2row] -= sign * original
        end
    end
    return net_base
end

function PPF.init_state(b::PowerModelsBackend, refs::AbstractVector{ComponentRef})
    work = deepcopy(b.data)
    remove_switched_susceptance!(work, b.controls)

    # write injections into the parameter vector
    pf_data = PM.instantiate_pf_data(work)
    limits = limit_terms(work, pf_data, b.controls, b.control_method)
    release_limited_buses!(pf_data, limits)
    sys = PM.build_pf_system(pf_data)
    shunts = shunt_terms(work, pf_data, b.controls, b.control_method)
    terms = ControlTerm[limits; shunts]
    if !isempty(terms)
        start_slots!(sys.x0, pf_data, terms)
        sys = controlled_system(sys, terms)
    end

    slot_rows, originals = map_slots(work, pf_data, refs, limits)
    net_base = fixed_injections(sys.p0, slot_rows, originals)
    cache = PM._init_nl(sys, b.alg; b.solver_kwargs...)

    return PMState(
        work,
        sys,
        cache,
        pf_data,
        net_base,
        copy(sys.x0),   # cold_start
        slot_rows,
        terms,
        false,
        nothing,
        copy(sys.x0),   # last_solution, only read once has_solution is true
        false,
    )
end

# set_injections! converts sampled injections into the solver's parameter vector sys.p0.
# It is called once per sample, before the solver is invoked.
#
# - `x` is the sample's injections, in the order of the refs passed to init_state
# - `net` is the solver's parameter vector `sys.p0` with two entries per bus: net active
#   injection at `2i-1` and net reactive at `2i`
# - `state.net_base` is the fixed (static) injection at each bus
# - `state.slot_rows` gives the mapping between the sample's injection vector and the
#   solver's parameter vector. Each entry is a tuple of the bus row index, whether the
#   injection is active or reactive, and the sign to apply: +1 for a load, -1 for a
#   generator
function PPF.set_injections!(
        state::PMState,
        ::PowerModelsBackend,
        x::AbstractVector{<:Real},
    )
    length(x) == length(state.slot_rows) || throw(
        DimensionMismatch(
            "injection vector has length $(length(x)), expected " *
                "$(length(state.slot_rows))",
        ),
    )

    # First we reset to the base network (static) injections
    net = state.sys.p0
    copyto!(net, state.net_base)

    # Now add the sample's injections on top
    @inbounds for j in eachindex(state.slot_rows)
        row, is_p, sign = state.slot_rows[j]
        if is_p
            net[2row - 1] += sign * x[j] # active power injection
        else
            net[2row] += sign * x[j] # reactive power injection
        end
    end
    return state
end

# x holds the solution, with a voltage at each controlled bus
# PQ buses and controlled buses read vm and va from it
# PV buses read va only and keep their setpoint magnitude
# the slack keeps both its setpoint and a zero angle
function write_solution!(state::PMState, x::AbstractVector{Float64})
    pf = state.pf_data
    data = state.data
    for (i, bid) in enumerate(pf.am.idx_to_bus)
        bus = data["bus"]["$(bid)"]
        t = pf.bus_type_idx[i]
        if is_pq_bus(t)
            bus["vm"] = x[2i - 1]
            bus["va"] = x[2i]
        elseif is_pv_bus(t)
            bus["va"] = x[2i]
        elseif is_slack_bus(t)
            bus["va"] = 0.0
        end
    end
    for t in state.terms
        if t isa ShuntTerm
            data["shunt"][string(t.id)]["bs"] = t.bmin
        end
    end
    return data
end

# Solves from the start in sys.x0. Switched shunts first take any value in their range. They are
# then fixed at their nearest step, and the system is solved again from the first solution if
# that moved a shunt. Returns the solution and the iterations of both solves.
function solve_controlled!(state::PMState, b::PowerModelsBackend)
    release_steps!(state.terms)
    sol = PM._solve_nl!(state.cache, state.sys, b.alg; b.solver_kwargs...)
    iterations = sol.iterations
    if sol.converged && fix_steps!(state.terms, sol.x)
        copyto!(state.sys.x0, sol.x)
        sol = PM._solve_nl!(state.cache, state.sys, b.alg; b.solver_kwargs...)
        iterations += sol.iterations
    end
    return sol, iterations
end

function PPF.solve!(state::PMState, b::PowerModelsBackend; warmstart = nothing)
    state.flows = nothing
    state.solved = false

    if warmstart !== nothing && !(warmstart isa PMState)
        throw(
            ArgumentError(
                "warmstart must be a previously solved state of the PowerModels " *
                    "backend, got $(typeof(warmstart))",
            ),
        )
    end

    info = try
        # sys.x0 is the solver's starting point, not an injection
        if warmstart === nothing || !warmstart.has_solution
            copyto!(state.sys.x0, state.cold_start)
        else
            copyto!(state.sys.x0, warmstart.last_solution)
        end

        sol, iterations = solve_controlled!(state, b)
        if sol.converged
            # sol.x is the converged solver state, voltages and PV and slack unknowns. It is
            # kept as it is for warm starts, and controlled buses are read as voltages
            copyto!(state.last_solution, sol.x)
            state.has_solution = true
            write_solution!(state, slot_voltages!(similar(sol.x), sol.x, state.terms))
        end
        SolveInfo(sol.converged, iterations, sol.residual_norm)
    catch err
        # Divergences are recorded
        err isa InterruptException && rethrow()
        SolveInfo(false, -1, Inf)
    end

    state.solved = info.converged
    return info
end

PPF.supports_warmstart(::PowerModelsBackend) = true

function bus_entry(state::PMState, bus::Int)
    entry = get(state.data["bus"], string(bus), nothing)
    entry === nothing && throw(ArgumentError("no bus $(bus) in the network"))
    return entry
end

PPF.extract(s::PMState, ::PowerModelsBackend, q::VoltageMagnitude) =
    Float64(bus_entry(s, q.bus)["vm"])

PPF.extract(s::PMState, ::PowerModelsBackend, q::VoltageAngle) =
    Float64(bus_entry(s, q.bus)["va"])

function branch_flow(s::PMState, b::PowerModelsBackend, from::Int, to::Int)
    key = (from, to)
    key in b.ambiguous_pairs && throw(
        ArgumentError(
            "parallel branches between buses $(from) and $(to) make a branch flow " *
                "quantity ambiguous",
        ),
    )
    entry = get(b.branch_lookup, key, nothing)
    entry === nothing && throw(ArgumentError("no branch between buses $(from) and $(to)"))

    id, at_from = entry
    if s.flows === nothing
        s.flows = PM.calc_branch_flow_ac(s.data)
    end
    return s.flows["branch"][id], at_from
end

function PPF.extract(s::PMState, b::PowerModelsBackend, q::BranchActivePower)
    flow, at_from = branch_flow(s, b, q.from, q.to)
    return Float64(at_from ? flow["pf"] : flow["pt"])
end

function PPF.extract(s::PMState, b::PowerModelsBackend, q::BranchReactivePower)
    flow, at_from = branch_flow(s, b, q.from, q.to)
    return Float64(at_from ? flow["qf"] : flow["qt"])
end

# The output of the bus is split so that each generator uses the same fraction of its range.
function PPF.extract(s::PMState, b::PowerModelsBackend, q::GeneratorReactivePower)
    if !(ReactiveLimits(q.gen) in b.controls)
        throw(ArgumentError("$(q) needs ReactiveLimits on generator $(q.gen)"))
    end
    gen = s.data["gen"][string(q.gen)]
    slot = 2 * s.pf_data.am.bus_to_idx[gen["gen_bus"]] - 1
    t = s.terms[findfirst(t -> t.slot == slot, s.terms)]::LimitTerm
    u = term_values(t, s.last_solution)[1]
    if t.qmin == t.qmax
        return Float64(gen["qmin"])
    end
    fraction = (u - t.qmin) / (t.qmax - t.qmin)
    # this form is exact at both limits
    return Float64((1 - fraction) * gen["qmin"] + fraction * gen["qmax"])
end

# write_solution! puts the step of a switched shunt in the network data
function PPF.extract(s::PMState, ::PowerModelsBackend, q::ShuntSusceptance)
    shunt = get(get(s.data, "shunt", Dict{String, Any}()), string(q.shunt), nothing)
    if shunt === nothing
        throw(ArgumentError("$(q) refers to a shunt that does not exist"))
    end
    return Float64(shunt["bs"])
end

function solved_label(s::PMState)
    if s.solved
        return "solved"
    end
    return "unsolved"
end

Base.show(io::IO, s::PMState) = print(
    io,
    "PMState(",
    length(s.data["bus"]),
    " buses, ",
    length(s.slot_rows),
    " injection slots, ",
    solved_label(s),
    ")",
)

Base.show(io::IO, ::MIME"text/plain", s::PMState) = PPF.show_tree(
    io,
    "PowerModelsBackend state",
    [
        "network: $(get(s.data, "name", "unnamed"))" => PPF.network_counts(s.data),
        "injection slots: $(length(s.slot_rows))",
        "solved: $(s.solved)",
        "warm start available: $(s.has_solution)",
    ],
)

end
