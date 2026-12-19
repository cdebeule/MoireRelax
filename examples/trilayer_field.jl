# A twisted homotrilayer whose two interfaces have the twist angles θ and -nθ, with or without a perpendicular
# electric field: relaxation at a series of angles, field sweeps (poling and hysteresis loops), and the sliding of the
# outer layers (scans and maps of the relaxed energy against their shift, and its minimum), with figures: the local
# energies and the polarization of the relaxed moiré, the net polarization and the energies against the field, and the
# sliding. examples/README.md, Twisted trilayers in a field, describes the model, the functions, the figures and the
# files. Run from the repository root with `julia -t auto --project=examples examples/trilayer_field.jl`
# (examples/Project.toml has CairoMakie and JLD2); the runs write their files (JLD2) and the figures (PNG) to
# output/trilayer_field/.

using MoireRelax
using LinearAlgebra, StaticArrays, Printf, Random
using JLD2, CairoMakie

# V1(ϕ12) + V1(ϕ23) + V2(ϕ13) at a grid point and its derivatives with respect to the fields u_a = u1 - u3 and
# u_s = u1 - 2u2 + u3, for the coefficients P1, P2 of V1, V2 (static vectors) and the shift δ of the outer layers
@inline function local_terms(ϕ0, ua, us, P1, P2, δ, n)
    ua += δ
    v12, d12 = VdV_fast(ϕ0 + (ua + us) / 2, P1...)                 # ϕ12 = ϕ0 + u1 - u2
    v23, d23 = VdV_fast(-n * ϕ0 + (ua - us) / 2, P1...)            # ϕ23 = -n ϕ0 + u2 - u3
    v13, d13 = VdV_fast((1 - n) * ϕ0 + ua, P2...)                  # ϕ13 = (1 - n) ϕ0 + u1 - u3
    return v12 + v23 + v13, (d12 + d23) / 2 + d13, (d12 - d23) / 2   # V, ∂V/∂u_a, ∂V/∂u_s
end

# ⟨V1(ϕ12) + V1(ϕ23) + V2(ϕ13)⟩ for the fields u = [ua_para ua_perp us_para us_perp], and its gradient into dVdu unless
# dVdu === nothing; with the coefficients of the polarizations in place of P1, P2, the mean polarization ⟨P⟩
potential!(dVdu, u, moire, ws, P1, P2, δ, n::Integer) =
    stacking_energy!((ϕ0, ua, us) -> local_terms(ϕ0, ua, us, P1, P2, δ, n), dVdu, u, moire, ws)

# the mean force ⟨∂V/∂u_a⟩ (meV/cell/a) on the state u: the derivative of the relaxed energy with respect to the shift
# δ (the relaxation is stationary in u), its two components as means over the grid (Workspace: they are not invariant)
function mean_force(u, θ, n, δ, mdl, ws::Workspace)
    moire = MoireGeometry(moire_matrix(θ), ws)
    component(i) = stacking_energy!(nothing, u, moire, ws) do ϕ0, ua, us
        _, da, _ = local_terms(ϕ0, ua, us, mdl.P1, mdl.P2, δ, n)
        return da[i], zero(ua), zero(us)
    end
    return SA[component(1), component(2)]
end

# workspace with two fields (symmetry = :none or :C3)
function workspace(N_shell; symmetry = :none)
    return symmetry === :C3 ? WorkspaceC3(N_shell, 2) : symmetry === :none ? Workspace(N_shell, 2) :
           throw(ArgumentError("unknown symmetry $symmetry: use :none or :C3"))
end

# the model in the field E (V/nm): the compliances K of u_a and u_s, the coefficients P1, P2 of V1 - E P1 and V2 - E P2
# (100 meV per V/nm and e Å), those of the polarizations Q1, Q2, the stiffness k of V1 - E P1 at its minimum and the
# harmonic coupling C of the preconditioner
function model(μ, λ, V1g, V2g, Pg1, Pg2, E, ws)
    P1, P2 = SVector{5,Float64}(V1g .- 100E .* Pg1), SVector{5,Float64}(V2g .- 100E .* Pg2)
    k = stiffness(P1, ws)
    K = [2 / (λ + 2μ)  2 / μ  6 / (λ + 2μ)  6 / μ]                      # E_el = E_mono[u_a]/2 + E_mono[u_s]/6
    C = [k/2 0.0; 0.0 k/2]
    return (; K, C, k, E, P1, P2, Q1 = SVector{5,Float64}(Pg1), Q2 = SVector{5,Float64}(Pg2))
end

# relaxes at the angle θ (degrees) and the shift δ from u0 -> (u, E_el, E_V, converged, ⟨P⟩)
function relax(θ, n, δ, mdl, ws; solver, u0 = ComplexF64[], opts...)
    moire = MoireGeometry(moire_matrix(θ), ws)
    label = @sprintf("θ = %6.3f   n = %d   δ = (%.4f, %.4f)   E = %7.3f", θ, n, δ..., mdl.E)
    (; u, E_el, E_V, converged) = relax_moire((dVdu, u) -> potential!(dVdu, u, moire, ws, mdl.P1, mdl.P2, δ, n),
                                              mdl.K, mdl.C, moire, ws; solver, u0, label, opts...)
    return u, E_el, E_V, converged, potential!(nothing, u, moire, ws, mdl.Q1, mdl.Q2, δ, n)
end

# the shift δ of the outer layers that gives the configuration Δ = t1 a1 + t2 a2 = (n + 1) δ / 2
function δ_of(t1, t2, n)
    n == -1 && throw(ArgumentError("n = -1: Δ = (n + 1) δ / 2 does not depend on δ"))
    return 2 * (t1 * a1 + t2 * a2) / (n + 1)
end

# the coordinates t = (t1, t2) of a configuration Δ = t1 a1 + t2 a2
config_coordinates(Δ) = [a1 a2] \ Δ

# saved fields of a solution; δ as a plain vector, so that the files load without StaticArrays
solution(u, δ, converged, P) = (ua_para = u[:, 1], ua_perp = u[:, 2], us_para = u[:, 3], us_perp = u[:, 4],
                                δ = collect(δ), converged, P)

# parameter box and parameter file
function save_params(folder, ws, mdl, n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, solver; δ = nothing)
    symmetry = ws isa WorkspaceC3 ? "C3" : "none"
    print_params("Twisted trilayer",
                 Any[("lambda", λ, "meV/cell"); ("mu", μ, "meV/cell"); ("n", n);
                     coef_rows(V1g, ""); coef_rows(V2g, " (13)"); coef_rows(Pg1, " (P)", "e Å");
                     coef_rows(Pg2, " (P13)", "e Å"); ("E", mdl.E, "V/nm"); ("solver", String(solver));
                     ("symmetry", symmetry); ("N_shell", N_shell); ("N_star", size(ws.bvecs, 2) * multiplicity(ws) ÷ 3);
                     ("N_nodes", ws.N); ("k", @sprintf("%.6g", mdl.k), "meV/cell/a²")])
    extra = δ === nothing ? (;) : (; δ = collect(δ))
    jldsave(folder * "params_$(N_shell).jld2"; n, μ, λ, V1g, V2g, Pg1, Pg2, E = mdl.E, N_shell, bvecs = ws.bvecs,
            symmetry, extra...)
end

"""
    run_sweep(var_θ, n, μ, λ, V1g, V2g, N_shell, folder; δ = 0, Pg1 = zeros(5), Pg2 = zeros(5), E = 0.0,
              solver = :lbfgs, symmetry = :none, opts...)

Relaxes at the angles `var_θ` (degrees, best downward: each from the extrapolation of the last three) at the fixed
shift `δ` and field `E`; one file per angle (in the subfolder C3/ with `symmetry = :C3`, δ = 0 only).
"""
function run_sweep(var_θ, n, μ, λ, V1g, V2g, N_shell, folder; δ = SA[0.0, 0.0], Pg1 = zeros(5), Pg2 = zeros(5),
                   E = 0.0, solver = :lbfgs, symmetry = :none, opts...)
    symmetry === :C3 && !iszero(δ) && throw(ArgumentError("C3 symmetry needs δ = 0"))
    symmetry === :C3 && (folder *= "C3/"; mkpath(folder))
    ws = workspace(N_shell; symmetry)
    mdl = model(μ, λ, V1g, V2g, Pg1, Pg2, E, ws)
    save_params(folder, ws, mdl, n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, solver; δ)
    tag = iszero(E) ? "" : "_E$(E)"
    θ_prev, u_prev = Float64[], Matrix{ComplexF64}[]                    # the last (up to) three solutions
    for θ in var_θ
        u, E_el, E_V, converged, P = relax(θ, n, δ, mdl, ws; solver, u0 = extrapolate(θ, θ_prev, u_prev), opts...)
        jldsave(folder * "u_$(θ)$(tag)_$(N_shell).jld2"; θ, n, E, E_el, E_V, solution(u, δ, converged, P)...)
        push!(θ_prev, θ); push!(u_prev, u)
        length(θ_prev) > 3 && (popfirst!(θ_prev); popfirst!(u_prev))
    end
end

# the path of a hysteresis loop: 0 → Emax → -Emax → Emax in steps ΔE (passes 1: poling, 2: down, 3: up)
loop_path(Emax, ΔE) = [0:ΔE:Emax; Emax-ΔE:-ΔE:-Emax; -Emax+ΔE:ΔE:Emax]

# a random kick of size seed of the state u, in the scaled variables of LBFGS (u = S x, Hessian ≈ 1); with WorkspaceC3,
# it keeps the C3 symmetry
function kick(u, seed, mdl, moire, ws; rng = Random.default_rng())
    S, = precond(mdl.K, mdl.C, moire.L, moire; mult = multiplicity(ws))
    return u .+ transform!(similar(u), S, seed .* randn(rng, ComplexF64, size(u)))
end

"""
    field_sweep(θ, Es, n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, folder; δ = 0, u0 = ComplexF64[], probes = [0.0],
                n_kick = 0, seed = 0.3, follow = :branch, rng = Random.default_rng(), solver = :lbfgs,
                symmetry = :none, opts...) -> u, P

Relaxes at the angle θ and shift δ along the fields `Es`, each from the previous state. At the fields in `probes`, it
also relaxes from a cold start and from `n_kick` kicks of the state, saves them and reports any that is lower than the
branch; `follow = :lowest` goes on from the lowest. Returns the last state and P(E).
"""
function field_sweep(θ, Es, n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, folder; δ = SA[0.0, 0.0], u0 = ComplexF64[],
                     probes = [0.0], n_kick = 0, seed = 0.3, follow = :branch, rng = Random.default_rng(),
                     solver = :lbfgs, symmetry = :none, opts...)
    symmetry === :C3 && !iszero(δ) && throw(ArgumentError("C3 symmetry needs δ = 0"))
    symmetry === :C3 && (folder *= "C3/"; mkpath(folder))
    ws = workspace(N_shell; symmetry)
    save_params(folder, ws, model(μ, λ, V1g, V2g, Pg1, Pg2, 0.0, ws), n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, solver; δ)
    moire, energy = MoireGeometry(moire_matrix(θ), ws), r -> r[2] + r[3]
    nE = length(Es)
    u, P, E_el, E_V, pass = u0, zeros(nE), zeros(nE), zeros(nE), ones(Int, nE)
    probe = (step = Int[], name = String[], P = Float64[], E = Float64[])
    for (i, E) in enumerate(Es)
        i > 2 && (pass[i] = pass[i-1] + (sign(Es[i] - Es[i-1]) != sign(Es[i-1] - Es[i-2])))   # reversal: next pass
        mdl = model(μ, λ, V1g, V2g, Pg1, Pg2, E, ws)
        file(name) = folder * "u_$(θ)_E$(E)_p$(pass[i])" * (name == "branch" ? "" : "_$name") * "_$(N_shell).jld2"
        save(name, r) = jldsave(file(name); θ, n, E, pass = pass[i], name, E_el = r[2], E_V = r[3],
                                solution(r[1], δ, r[4], r[5])...)
        r = relax(θ, n, δ, mdl, ws; solver, u0 = u, opts...)
        if any(p -> isapprox(E, p; atol = 1e-9), probes)
            starts = ["cold" => ComplexF64[]; ["kick$k" => kick(r[1], seed, mdl, moire, ws; rng) for k in 1:n_kick]]
            cands = ["branch" => r; [name => relax(θ, n, δ, mdl, ws; solver, u0 = s, opts...) for (name, s) in starts]]
            for (name, c) in cands
                push!(probe.step, i); push!(probe.name, name); push!(probe.P, c[5]); push!(probe.E, energy(c))
                name == "branch" || save(name, c)
                energy(c) < energy(r) - 1e-6 &&
                    @printf("    %s is lower than the branch by %.2e meV/cell\n", name, energy(r) - energy(c))
            end
            follow === :lowest && (r = last(argmin(c -> energy(last(c)), cands)))
        end
        u, E_el[i], E_V[i], converged, P[i] = r
        @printf("    ⟨P⟩ = %.6f e Å\n", P[i])
        save("branch", r)
    end
    jldsave(folder * "loop_$(θ)_$(N_shell).jld2"; θ, n, Es = collect(Es), pass, P, E_el, E_V, Pg = Pg1, Vg = V1g,
            probes, probe_step = probe.step, probe_name = probe.name, probe_P = probe.P, probe_E = probe.E)
    return u, P
end

"""
    shift_map(θ, n, t1s, t2s, μ, λ, V1g, V2g, N_shell, folder; Pg1 = zeros(5), Pg2 = zeros(5), E = 0.0,
              solver = :lbfgs, opts...) -> Emap

The relaxed energy at the angle θ over the configurations Δ = t1 a1 + t2 a2 (t1 in `t1s`, t2 in `t2s`), in a snake
order, each from the previous solution; writes the energies, mean forces and polarizations of the map.
"""
function shift_map(θ, n, t1s, t2s, μ, λ, V1g, V2g, N_shell, folder; Pg1 = zeros(5), Pg2 = zeros(5), E = 0.0,
                   solver = :lbfgs, opts...)
    ws = workspace(N_shell)
    mdl = model(μ, λ, V1g, V2g, Pg1, Pg2, E, ws)
    save_params(folder, ws, mdl, n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, solver)
    n1, n2 = length(t1s), length(t2s)
    Emap, Pmap, Fmap = zeros(n1, n2), zeros(n1, n2), zeros(2, n1, n2)
    u = ComplexF64[]
    for (j, t2) in enumerate(t2s), i in (isodd(j) ? eachindex(t1s) : reverse(eachindex(t1s)))
        δ = δ_of(t1s[i], t2, n)
        u, E_el, E_V, converged, P = relax(θ, n, δ, mdl, ws; solver, u0 = u, opts...)
        Emap[i, j], Pmap[i, j], Fmap[:, i, j] = E_el + E_V, P, mean_force(u, θ, n, δ, mdl, ws)
    end
    i, j = Tuple(argmin(Emap))
    @printf("lowest of the map: E = %.6f at Δ = (%.3f, %.3f) (a1, a2) coordinates\n", Emap[i, j], t1s[i], t2s[j])
    jldsave(folder * "shiftmap_$(θ)_$(N_shell).jld2"; θ, n, E, t1s = collect(t1s), t2s = collect(t2s), Emap, Pmap, Fmap)
    return Emap
end

"""
    shift_minimize(θ, n, t0, μ, λ, V1g, V2g, N_shell, folder; Pg1 = zeros(5), Pg2 = zeros(5), E = 0.0,
                   u0 = ComplexF64[], rtol = 1e-6, solver = :lbfgs, opts...) -> t, Emin, u

Minimizes the relaxed energy at the angle θ over the configuration Δ = t[1] a1 + t[2] a2 from `t0`, by LBFGS with
the mean force as the gradient, each evaluation a relaxation from the previous one (the inner tolerance in `opts`
tighter than `rtol`). Returns t, the energy and the state.
"""
function shift_minimize(θ, n, t0, μ, λ, V1g, V2g, N_shell, folder; Pg1 = zeros(5), Pg2 = zeros(5), E = 0.0,
                        u0 = ComplexF64[], rtol = 1e-6, solver = :lbfgs, opts...)
    ws = workspace(N_shell)
    mdl = model(μ, λ, V1g, V2g, Pg1, Pg2, E, ws)
    save_params(folder, ws, mdl, n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, solver)
    s = sqrt(2mdl.k)                                                # scale: x = s δ has a Hessian ≈ 1
    inner = Ref{Any}((u0, 0.0, 0.0, false, 0.0))                    # the inner solution at the last x
    xlast = Float64[]                                               # that x
    function fg!(F, G, x)
        δ = SVector{2}(x) / s
        x == xlast || (inner[] = relax(θ, n, δ, mdl, ws; solver, u0 = inner[][1], opts...); copy!(xlast, x))
        G === nothing || (G .= mean_force(inner[][1], θ, n, δ, mdl, ws) / s)
        return inner[][2] + inner[][3]
    end
    res = minimize_lbfgs(fg!, s * collect(δ_of(t0[1], t0[2], n)); rtol)
    Optim.converged(res) || @warn "shift_minimize did not converge"
    δ = SVector{2}(Optim.minimizer(res)) / s
    fg!(0.0, nothing, Optim.minimizer(res))                         # the state at the minimum (relaxed unless last)
    u, E_el, E_V, converged, P = inner[]
    t = config_coordinates((n + 1) * δ / 2)
    @printf("minimum: E = %.6f at Δ = (%.4f, %.4f) (a1, a2) coordinates, δ = (%.4f, %.4f) a, ⟨P⟩ = %.5f\n",
            E_el + E_V, t..., δ..., P)
    jldsave(folder * "u_$(θ)_dmin_$(N_shell).jld2"; θ, n, E, t = collect(t), E_el, E_V, solution(u, δ, converged, P)...)
    return t, E_el + E_V, u
end

# relaxes at the angle θ and the configuration Δ = t (a1 + a2)/3 from u0, and writes the state -> (u, E)
function relax_and_save(θ, t, n, mdl, ws, N_shell, folder; solver, u0, opts...)
    δ = δ_of(t / 3, t / 3, n)
    u, E_el, E_V, converged, P = relax(θ, n, δ, mdl, ws; solver, u0, opts...)
    jldsave(folder * "u_$(θ)_$(t)_$(N_shell).jld2"; θ, t, n, E = mdl.E, E_el, E_V, solution(u, δ, converged, P)...)
    return u, E_el + E_V
end

"""
    shift_scan(θ, n, ts, μ, λ, V1g, V2g, N_shell, folder; Pg1 = zeros(5), Pg2 = zeros(5), E = 0.0, solver = :lbfgs,
               opts...) -> E

The energy along Δ = t (a1 + a2)/3 at the angle θ (for n = 1, from AtA at t = 0 to AtB at t = 1), each shift from
the previous one.
"""
function shift_scan(θ, n, ts, μ, λ, V1g, V2g, N_shell, folder; Pg1 = zeros(5), Pg2 = zeros(5), E = 0.0,
                    solver = :lbfgs, opts...)
    ws = workspace(N_shell)
    mdl = model(μ, λ, V1g, V2g, Pg1, Pg2, E, ws)
    save_params(folder, ws, mdl, n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, solver)
    u, E = ComplexF64[], zeros(length(ts))
    for (i, t) in enumerate(ts)
        u, E[i] = relax_and_save(θ, t, n, mdl, ws, N_shell, folder; solver, u0 = u, opts...)
        @printf("Δ = %.2f (a1 + a2)/3   E = %.6f\n", t, E[i])
    end
    jldsave(folder * "shift_$(θ)_$(N_shell).jld2"; θ, n, ts = collect(ts), E)
    return E
end

"""
    shift_sweep(θs, n, ts, μ, λ, V1g, V2g, N_shell, folder; Pg1 = zeros(5), Pg2 = zeros(5), E = 0.0,
                solver = :lbfgs, opts...)

`shift_scan` at each angle in `θs` (best downward), each configuration from the extrapolation in θ of the same shift.
"""
function shift_sweep(θs, n, ts, μ, λ, V1g, V2g, N_shell, folder; Pg1 = zeros(5), Pg2 = zeros(5), E = 0.0,
                     solver = :lbfgs, opts...)
    ws = workspace(N_shell)
    mdl = model(μ, λ, V1g, V2g, Pg1, Pg2, E, ws)
    save_params(folder, ws, mdl, n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, solver)
    θ_prev, u_prev = Float64[], [Matrix{ComplexF64}[] for _ in ts]  # the last (up to) three angles, per shift
    for θ in θs
        u, E = ComplexF64[], zeros(length(ts))
        for (i, t) in enumerate(ts)
            u0 = isempty(θ_prev) ? u : extrapolate(θ, θ_prev, u_prev[i])
            u, E[i] = relax_and_save(θ, t, n, mdl, ws, N_shell, folder; solver, u0, opts...)
            push!(u_prev[i], u)
            length(u_prev[i]) > 3 && popfirst!(u_prev[i])
        end
        push!(θ_prev, θ)
        length(θ_prev) > 3 && popfirst!(θ_prev)
        jldsave(folder * "shift_$(θ)_$(N_shell).jld2"; θ, n, ts = collect(ts), E)
        println("θ = $θ:  E = ", E)
    end
end

# runs f() and prints how long it took
timed(f, what) = (t = @elapsed(f()); @printf("%s: %.1f s\n", what, t))

# a state written by the runs: its fields u = [ua_para ua_perp us_para us_perp], its shift δ and the file's contents
function load_state(file)
    d = load(file)
    return [d["ua_para"] d["ua_perp"] d["us_para"] d["us_perp"]], SVector{2}(d["δ"]), d
end

# the derivative of the grid array F along its dimension dim, the coordinate s_dim of the cell (grid points at
# s = (k - 1)/N): periodic, by fourth-order centered differences
function grid_derivative(F, dim)
    N = size(F, dim)
    at(k) = circshift(F, ntuple(d -> d == dim ? -k : 0, ndims(F)))     # F at the point k steps further along dim
    return (N / 12) .* (8 .* (at(1) .- at(-1)) .- (at(2) .- at(-2)))
end

# the local fields of the state u (shift δ) at the angle θ and the field E (V/nm), on the grid of the workspace ws,
# which has the modes of the run (a finer grid gives smoother maps): the stacking energy V1(ϕ12) + V1(ϕ23) + V2(ϕ13),
# the polarization P and the electric energy -E P of the interfaces, and the elastic energy density of the three
# layers, e1(u_a)/2 + e1(u_s)/6, with e1 = (λ + μ)/2 (∇⋅u)² + μ/2 |γ|² that of one layer and γ = (∂x + i∂y)(u_x + i u_y)
# its shear strain. In meV/cell and e Å per cell; their means over the cell are ⟨V⟩, E_el, -E⟨P⟩ and ⟨P⟩.
function local_maps(u, δ, θ, E, n, μ, λ, V1g, V2g, Pg1, Pg2, ws)
    moire = MoireGeometry(moire_matrix(θ), ws)
    D = copy(to_grid!(ws, u, moire))                                # u_a and u_s (u_x + i u_y, units a) on the grid
    vec2(w) = SA[real(w), imag(w)]
    function on_grid(c1, c2)                                        # the sum over the interfaces, coefficients c1, c2
        s1, s2 = SVector{5,Float64}(c1), SVector{5,Float64}(c2)
        return [first(local_terms(ϕ0, vec2(a), vec2(s), s1, s2, δ, n))
                for (ϕ0, a, s) in zip(ws.ϕ0, view(D, :, :, 1), view(D, :, :, 2))]
    end
    P = on_grid(Pg1, Pg2)
    G = moire.G / (2π * moire.L)                                    # ∂r = G ∂s / 2π, r in units L and u in units a
    d1, d2 = grid_derivative(D, 1), grid_derivative(D, 2)
    dx, dy = G[1, 1] .* d1 .+ G[1, 2] .* d2, G[2, 1] .* d1 .+ G[2, 2] .* d2     # ∂x and ∂y of u_x + i u_y
    div, γ = real.(dx) .+ imag.(dy), dx .+ im .* dy
    e1 = (λ + μ) / 2 .* div .^ 2 .+ μ / 2 .* abs2.(γ)
    return (; moire, stacking = on_grid(V1g, V2g), elastic = e1[:, :, 1] ./ 2 .+ e1[:, :, 2] ./ 6,
            electric = -100E .* P, P)
end

### Material parameters (meV per monolayer cell; P in e Å per cell)

# graphene (Carr et al., Phys. Rev. B 98, 224102 (2018)), without polarization
# μ = 47352
# λ = 69518 - μ
# V1g = [4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0]
# V2g = zeros(5)
# Pg1 = Pg2 = zeros(5)

# R-stacked MoS2: Lamé constants and stacking potential of 0° MoS2 (Carr et al., Phys. Rev. B 98, 224102 (2018));
# out-of-plane dipole of an interface and its coupling to the field (D. Bennett, Phys. Rev. B 105, 235445 (2022))
μ = 31548
λ = 49866 - μ
V1g = [14.02 / 2, -2.542 / 2, -0.884 / 2, 0, 0]         # neighboring layers [c1, c2, c3, p1, p3]
V2g = [-0.5, 0, 0, 0, 0]                                # outer layers (e.g. zeros(5) or [0.1, 0, 0, 0, 0])
# dipole per cell of an interface (e Å): the DFT fit of Bennett for 3R MoS2 (SI, Table II), whose first- and
# third-star coefficients 0.134e-2 and -0.0288e-2 are -2 p1 and -2 p3 here (README.md, Polarization): 0.0042 at AB
Pg1 = [0, 0, 0, -0.134e-2 / 2, 0.0288e-2 / 2]
Pg2 = zeros(5)                                          # polarization of the outer pair (0: none)

n = 2                                                   # (θ12, θ23) = (θ, -nθ)
folder = "output/trilayer_field/RtMoS2_n$(n)/"
mkpath(folder)

### Computational parameters

solver = :lbfgs                                         # :lbfgs or :diis
symmetry = :C3                                          # :none or :C3 (run_sweep and field_sweep at δ = 0)
opts = solver === :lbfgs ? (; atol = 1e-7, max_iter = 3000) : (;)   # keywords of relax_moire (README.md, Tolerance)
E = 0.0                                                 # perpendicular field (V/nm) of the angle sweep and shift scans
Random.seed!(1)                                         # the kicks of field_sweep

# sweep down from 1°, where a cold start (u = 0) converges; small angles need more shells to resolve the walls
# (R-stacked MoS2, n = 2: N_shell = 100 converges down to 0.02°, 0.01° needs ~200)
N_shell = 40
var_θ = reverse(0.2:0.1:1.0)
# N_shell = 200
# var_θ = [1.0:-0.1:0.2; 0.1:-0.01:0.01]

### Runs

# angles at δ = 0 and the field E
timed("angle sweep") do
    run_sweep(var_θ, n, μ, λ, V1g, V2g, N_shell, folder; Pg1, Pg2, E, solver, symmetry, opts...)
end

# fields at one angle: poling from 0 to 1 V/nm, with probes of other states at zero field (a hysteresis loop:
# Es = loop_path(1.0, 0.1))
timed("field sweep") do
    field_sweep(0.5, 0:0.1:1.0, n, μ, λ, V1g, V2g, Pg1, Pg2, N_shell, folder; n_kick = 2, seed = 0.3, solver,
                symmetry, opts...)
end

# energy against the configuration Δ = t (a1 + a2)/3 at one angle
timed("shift scan") do
    shift_scan(0.5, n, 0.0:0.1:1.0, μ, λ, V1g, V2g, N_shell, folder; Pg1, Pg2, E, solver, opts...)
end

# sliding: the relaxed energy over the configurations Δ of the unit cell at one angle (a coarse map), then the minimum
# from its lowest point
timed("shift map and minimum") do
    θ, ts = 0.5, 0:0.1:0.9
    Emap = shift_map(θ, n, ts, ts, μ, λ, V1g, V2g, N_shell, folder; Pg1, Pg2, E, solver, opts...)
    i, j = Tuple(argmin(Emap))
    shift_minimize(θ, n, (ts[i], ts[j]), μ, λ, V1g, V2g, N_shell, folder; Pg1, Pg2, E, solver, opts...)
end

# energy against Δ at each angle (longer: e.g. for n = 1, N_shell = 100 and θs = reverse(0.02:0.01:1.0))
# timed("shift sweep") do
#     shift_sweep(reverse(0.2:0.1:1.0), n, 0.0:0.1:1.0, μ, λ, V1g, V2g, N_shell, folder; Pg1, Pg2, E, solver, opts...)
# end

### Figures (CairoMakie), from the files of the runs, written to the same folder

# text sizes of the axes and colorbars, as in examples/bilayer.jl
axis_text = (xlabelsize = 21, ylabelsize = 21, xticklabelsize = 17, yticklabelsize = 17, titlesize = 20)
cbar_text = (labelsize = 21, ticklabelsize = 17)

# saves the figure, at the size of its content, as folder/name
function save_figure(fig, name)
    resize_to_layout!(fig)
    file = folder * name
    save(file, fig; px_per_unit = 2)
    println("figure saved as ", file)
end

# the relaxed moiré at the angle θ and the field E (a state of the field sweep): the local stacking, elastic and
# electric energies and the polarization, on a finer grid with the modes of the run, at Cartesian points (units of L)
function figure_maps(θ, E)
    u, δ, st = load_state(folder * "C3/u_$(θ)_E$(E)_p1_$(N_shell).jld2")
    ws = WorkspaceC3(N_shell, 2, 192)
    m = local_maps(u, δ, θ, E, n, μ, λ, V1g, V2g, Pg1, Pg2, ws)
    @printf("mean elastic energy of the map: %.6f meV/cell (E_el of the run: %.6f)\n",
            sum(m.elastic) / length(m.elastic), st["E_el"])
    xs = ys = range(-1.1, 1.1, 221)
    at_points(F) = grid_to_points(F, ws, m.moire, xs, ys)
    fig = Figure(size = (1150, 1150), fontsize = 16)
    panels = ((3, 1, m.stacking, L"stacking energy $V(\mathbf{r})$", L"$V$ (meV/cell)", :viridis),
              (3, 3, m.elastic, L"elastic energy $e_\mathrm{el}(\mathbf{r})$", L"$e_\mathrm{el}$ (meV/cell)", :magma),
              (4, 1, m.electric, L"electric energy $-E P(\mathbf{r})$", L"$-E P$ (meV/cell)", :RdBu),
              (4, 3, 1e3 .* m.P, L"polarization $P(\mathbf{r})$", L"$P$ ($10^{-3}$ e Å)", :RdBu))
    for (row, col, F, title, label, colormap) in panels
        ax = Axis(fig[row, col]; title, xlabel = row == 4 ? L"x / L" : "", ylabel = col == 1 ? L"y / L" : "",
                  limits = (-1.1, 1.1, -1.1, 1.1), axis_text...)
        Fxy = at_points(F)
        crange = colormap === :RdBu ? (; colorrange = (-1, 1) .* maximum(abs, Fxy)) : (;)   # zero in the middle
        Colorbar(fig[row, col + 1], heatmap!(ax, xs, ys, Fxy; colormap, crange...); label, cbar_text...)
    end
    for col in (1, 3)
        colsize!(fig.layout, col, Aspect(3, 1.0))      # square axes that fill their cells: the colorbars match them
    end
    θs, Es, Ls = @sprintf("%.2f", θ), @sprintf("%.1f", E), @sprintf("%.1f", m.moire.L)
    head = L"MoS$_2$ trilayer ($\theta$, $-%$(n)\theta$), $\theta = %$θs^\circ$, $L = %$Ls$ $a$, $E = %$Es$ V/nm"
    Label(fig[1, 1:4], head; fontsize = 22, tellwidth = false)
    P = st["P"]                                         # E_V of the run holds the electric energy -E⟨P⟩
    el, V, W, Pm = (@sprintf("%.3f", x) for x in (st["E_el"], st["E_V"] + 100E * P, -100E * P, P / 1e-4))
    totals = string(raw"$E_\mathrm{el} = ", el, raw"$, $\langle V \rangle = ", V, raw"$, $-E \langle P \rangle = ", W,
                    raw"$ meV/cell, $\langle P \rangle = ", Pm, raw" \times 10^{-4}$ e Å")
    Label(fig[2, 1:4], L"%$totals"; fontsize = 19, tellwidth = false)
    save_figure(fig, "maps_$(θ)_E$(E).png")
end

# the field sweep at the angle θ: the net polarization in units of the dipole P_AB of an AB interface, and the elastic,
# stacking and electric energies along the path, from their values at E = 0 (one line style per pass)
function figure_field(θ)
    d = load(folder * "C3/loop_$(θ)_$(N_shell).jld2")
    Es, pass, P, E_el, E_V, Pg = d["Es"], d["pass"], d["P"], d["E_el"], d["E_V"], d["Pg"]
    P_AB = -3sqrt(3) * (Pg[4] - Pg[5])                 # first and third stars
    electric = -100 .* Es .* P
    stacking = E_V .- electric                          # E_V of the runs holds the electric energy
    curves = (("elastic", E_el .- E_el[1], :royalblue), ("stacking", stacking .- stacking[1], :darkorange),
              ("electric", electric, :seagreen), ("total", E_el .+ E_V .- E_el[1] .- E_V[1], :black))
    fig = Figure(size = (1200, 520), fontsize = 16)
    ax1 = Axis(fig[2, 1]; xlabel = L"$E$ (V/nm)", ylabel = L"\langle P \rangle / P_\mathrm{AB}",
               title = "net polarization", axis_text...)
    ax2 = Axis(fig[2, 2]; xlabel = L"$E$ (V/nm)", ylabel = "change from E = 0 (meV/cell)", title = "energies",
               axis_text...)
    hlines!(ax2, [0]; color = :gray, linestyle = :dot)
    styles = (:solid, :dash, :dot, :dashdot)
    for p in unique(pass)
        sel = pass .== p
        lines!(ax1, Es[sel], P[sel] ./ P_AB; color = :black, linestyle = styles[mod1(p, 4)], label = "pass $p")
        for (name, y, color) in curves
            lines!(ax2, Es[sel], y[sel]; color, linestyle = styles[mod1(p, 4)], label = p == 1 ? name : nothing)
        end
    end
    length(unique(pass)) > 1 && axislegend(ax1; position = :lt)
    axislegend(ax2; position = :lb)
    θs = @sprintf("%.2f", θ)
    head = L"MoS$_2$ trilayer ($\theta$, $-%$(n)\theta$), $\theta = %$θs^\circ$: field sweep"
    Label(fig[1, 1:2], head; fontsize = 22, tellwidth = false)
    save_figure(fig, "field_$(θ).png")
end

# the sliding at the angle θ: the relaxed energy over the configurations Δ = t1 a1 + t2 a2 of the outer layers, with
# the mean force -dE/dδ as arrows (in the coordinates of Δ = (n + 1) δ / 2), the lowest point of the map and the minimum
# of shift_minimize, and the net polarization over the same configurations
function figure_sliding(θ)
    d = load(folder * "shiftmap_$(θ)_$(N_shell).jld2")
    t1s, t2s, Emap, Pmap, Fmap = d["t1s"], d["t2s"], d["Emap"], d["Pmap"], d["Fmap"]
    h = (t1s[2] - t1s[1]) / 2
    lim = (t1s[1] - h, t1s[end] + h, t2s[1] - h, t2s[end] + h)
    fig = Figure(size = (1200, 600), fontsize = 16)
    ax1 = Axis(fig[2, 1]; xlabel = L"t_1", ylabel = L"t_2", limits = lim, title = "relaxed energy", axis_text...)
    Colorbar(fig[2, 2], heatmap!(ax1, t1s, t2s, Emap; colormap = :viridis); label = L"$E$ (meV/cell)", cbar_text...)
    points = vec([Point2f(t1, t2) for t1 in t1s, t2 in t2s])
    forces = vec([Vec2f(([a1 a2] \ -Fmap[:, i, j]) * (n + 1) / 2) for i in eachindex(t1s), j in eachindex(t2s)])
    arrows2d!(ax1, points, forces; align = :center, lengthscale = 1.6h / maximum(norm, forces), minshaftlength = 0,
              shaftwidth = 1.5, tipwidth = 5, tiplength = 6, color = :white)   # the longest 0.8 of their spacing
    i, j = Tuple(argmin(Emap))
    scatter!(ax1, [t1s[i]], [t2s[j]]; marker = :star5, markersize = 20, color = :red, label = "lowest of the map")
    t = load(folder * "u_$(θ)_dmin_$(N_shell).jld2", "t")
    scatter!(ax1, [t[1]], [t[2]]; marker = :xcross, markersize = 20, color = :orange, label = "minimum")
    axislegend(ax1; position = :rt)
    ax2 = Axis(fig[2, 3]; xlabel = L"t_1", limits = lim, title = "net polarization", axis_text...)
    Pmax = 1e3 * maximum(abs, Pmap)
    Colorbar(fig[2, 4], heatmap!(ax2, t1s, t2s, 1e3 .* Pmap; colormap = :RdBu, colorrange = (-Pmax, Pmax));
             label = L"$\langle P \rangle$ ($10^{-3}$ e Å)", cbar_text...)
    for col in (1, 3)
        colsize!(fig.layout, col, Aspect(2, 1.0))
    end
    θs = @sprintf("%.2f", θ)
    head = L"MoS$_2$ trilayer ($\theta$, $-%$(n)\theta$), $\theta = %$θs^\circ$: sliding, $\Delta = t_1 a_1 + t_2 a_2$"
    Label(fig[1, 1:4], head; fontsize = 22, tellwidth = false)
    save_figure(fig, "sliding_$(θ).png")
end

figure_maps(0.5, 1.0)                                   # the last state of the field sweep above
figure_field(0.5)
figure_sliding(0.5)
