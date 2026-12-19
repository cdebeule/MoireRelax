# The example of the README, as a script: twisted bilayer graphene at 1°, relaxed with C3 symmetry.
# Run from the repository root with `julia -t auto --project=examples examples/readme.jl` (or `--project=.`).

using MoireRelax

# graphene [4], in meV per monolayer cell: the Lamé constants and the stacking potential (see below)
μ, λ = 47352.0, 69518.0 - 47352.0
V = StackingPotential(4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0)

function relax_twisted_bilayer(θ, V, λ, μ; N_shell = 30)
    ws = WorkspaceC3(N_shell, 1)                        # N_shell shells of modes, one field u = u1 - u2
    moire = MoireGeometry(moire_matrix(θ), ws)          # the moiré of the twist θ (degrees)
    K = 2layer_compliances(λ, μ)                        # compliances of u: the two layers in series
    C = fill(stiffness(V), 1, 1)                        # interface stiffness, to precondition the solver
    # the stacking energy at the local stacking ϕ0 + u (ϕ0: rigid layers), averaged over the grid, and its gradient
    potential!(dVdu, u) = stacking_energy!(Interface(V), dVdu, u, moire, ws)
    res = relax_moire(potential!, K, C, moire, ws)
    return res, to_grid!(ws, res.u, moire)              # u_x + i u_y on a real-space grid of the moiré cell (units a)
end

res, D = relax_twisted_bilayer(1.0, V, λ, μ)
println("E = ", res.E_el + res.E_V, " meV per monolayer cell, max |u| = ", maximum(abs, D), " a")
