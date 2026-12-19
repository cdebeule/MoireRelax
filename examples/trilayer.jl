# Alternating-twist trilayer graphene (layers at +θ/2, -θ/2, +θ/2): relaxation of the three layer displacements.
# Run from the repository root with `julia -t auto --project=examples examples/trilayer.jl` (or `--project=.`). The
# energies and the largest displacement of each layer are printed and written to output/trilayer.txt.

using MoireRelax, Printf

# graphene (Carr et al., Phys. Rev. B 98, 224102 (2018)), in meV per monolayer cell: the Lamé constants (λ + μ is the
# 2D bulk modulus, μ the shear modulus) and the stacking potential (Carr's coefficients halved, see the README)
const μ, λ = 47352.0, 69518.0 - 47352.0
const V = StackingPotential(4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0)

function relax_trilayer(θ; N_shell = 30, solver = :lbfgs)
    nf = 3                                              # the fields are the layer displacements u1, u2, u3
    ws = WorkspaceC3(N_shell, nf)
    moire = MoireGeometry(moire_matrix(θ), ws)
    K = repeat(layer_compliances(λ, μ), 1, nf)          # compliances (dilation, rotation) of each layer
    k = stiffness(V)                                    # interface stiffness at the minimum of V
    C = chain_laplacian([k, k])                         # harmonic coupling of the two interfaces (1, 2) and (2, 3)
    # local stacking energy: the disregistry is ϕ0 + u1 - u2 at the lower interface and -ϕ0 + u2 - u3 at the upper one
    function V3(ϕ0, u1, u2, u3)
        v12, d12 = V(ϕ0 + u1 - u2)
        v23, d23 = V(-ϕ0 + u2 - u3)
        return v12 + v23, d12, d23 - d12, -d23          # V, ∂V/∂u1, ∂V/∂u2, ∂V/∂u3
    end
    potential!(dVdu, u) = stacking_energy!(V3, dVdu, u, moire, ws)
    u, E_el, E_V, converged = relax_moire(potential!, K, C, moire, ws; solver, label = @sprintf("θ = %.2f°", θ))
    D = to_grid!(ws, u, moire)                          # u_x + i u_y of each layer on the grid (units of a)
    return u, E_el, E_V, [maximum(abs, view(D, :, :, f)) for f in 1:nf]
end

u, E_el, E_V, umax = relax_trilayer(1.0)
@printf("    largest displacement of each layer: %.4f, %.4f, %.4f a\n", umax...)
@printf("    the outer layers move alike, the middle one %.2f times as far (the center of mass stays put)\n",
        umax[2] / umax[1])
file = joinpath(mkpath("output"), "trilayer.txt")
open(file, "w") do io
    println(io, "# theta = 1 deg: E_el E_V (meV per monolayer cell), largest displacement of layers 1 2 3 (a)")
    println(io, join((E_el, E_V, umax...), " "))
end
println("data saved as ", file)
