# Twisted bilayer graphene on a √3 × √3 supercell of the moiré (three moiré cells): is the relaxed moiré stable against
# displacements that break the moiré periodicity? The relaxation on the supercell starts from the moiré-cell solution
# plus small random amplitudes in all the modes of the supercell, and the supercell fraction measures how much of the
# result is not moiré periodic: it goes back to zero for a stable moiré.
# Run from the repository root with `julia -t auto --project=examples examples/supercell.jl`.

using MoireRelax, Printf, Random

# graphene (Carr et al., Phys. Rev. B 98, 224102 (2018)), in meV per monolayer cell: the Lamé constants (λ + μ is the
# 2D bulk modulus, μ the shear modulus) and the stacking potential (Carr's coefficients halved, see the README)
const μ, λ = 47352.0, 69518.0 - 47352.0
const V = StackingPotential(4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0)

function relax_on(ws, θ; u0 = ComplexF64[], label = "")
    moire = MoireGeometry(moire_matrix(θ), ws)
    potential!(dVdu, u) = stacking_energy!(Interface(V), dVdu, u, moire, ws)
    return relax_moire(potential!, 2layer_compliances(λ, μ), fill(stiffness(V), 1, 1), moire, ws; u0, label)
end

function stability(θ; N_shell = 20, S = [1 -1; 1 2], noise = 0.05)
    ws1 = Workspace(N_shell, 1)                         # the moiré cell (no C3 symmetry imposed)
    wsS = Workspace(N_shell, 1; S)                      # the supercell: columns of S in units of the moiré lattice
    cell = relax_on(ws1, θ; label = "moiré cell       ")
    uS0 = transfer_modes(cell.u, ws1, wsS)              # the same solution on the modes of the supercell
    uS0 .+= noise * maximum(abs, uS0) .* randn(Xoshiro(1), ComplexF64, size(uS0))   # perturbed in every mode
    sup = relax_on(wsS, θ; u0 = uS0, label = "√3 × √3 supercell")
    @printf("    supercell fraction of u: %.1e at the start, %.1e relaxed\n", supercell_fraction(uS0, wsS),
            supercell_fraction(sup.u, wsS))
    @printf("    E(supercell) - E(moiré cell) = %.1e meV per monolayer cell\n",
            sup.E_el + sup.E_V - (cell.E_el + cell.E_V))
    return sup
end

stability(1.0)
