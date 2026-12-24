# MoireRelax.jl: the in-plane lattice relaxation of moiré materials in continuum elasticity theory. The displacement
# fields of the layers are Fourier series on the moiré cell (or a supercell of it), the stacking energy of each
# interface is evaluated on a real-space grid of the cell, with FFTs in between, and LBFGS or DIIS minimizes the elastic
# plus stacking energy. docs/reference.md documents the conventions, the method and every function.

module MoireRelax

using LinearAlgebra, StaticArrays, Printf, Polyester, FFTW, Optim
using NLSolversBase: only_fg!
import LineSearches
using PrecompileTools: @compile_workload
using PolyesterWeave: request_threads, free_threads!
using ThreadingUtilities: sleep_all_tasks

export Optim # scripts can call Optim.converged(res), Optim.minimizer(res), … on a result of minimize_lbfgs
export Lattice, Hexagonal, lattice_vectors, reciprocal_vectors, cell_area
export a1, a2, b1, b2, Acell, MoireGeometry, moire_matrix, twist_angle
export VdV_fast, StackingPotential, Interface, hessian, curvature, minimum_stacking, stiffness
export extrapolate, print_params, coef_rows
export AbstractWorkspace, Workspace, WorkspaceC3, make_bvecs, multiplicity, grid_orbits, ω3
export to_grid!, from_grid!, stacking_energy!
export coupling_laplacian, chain_laplacian, coupling_modes, damping!, damped_step!, precond, transform!
export MixerDIIS, mix!, get_error
export relax_moire, elastic_energy, layer_compliances, minimize_lbfgs, LBFGSResult, check_gradient
export supercell_wavevectors, transfer_modes, moire_periodic, supercell_fraction, field_synthesizer
export scalar_to_grid!, grid_to_points, cell_coordinates, rigid_disregistry

"""
    AbstractWorkspace

The supertype of the workspaces: `Workspace` (no symmetry, also for supercells) and `WorkspaceC3` (C3 symmetry). Other
packages can add their own (reference, Building on MoireRelax).
"""
abstract type AbstractWorkspace end

include("Lattice.jl")       # Lattice, Hexagonal: the lattice and reciprocal vectors, shells, rotation
include("Geometry.jl")      # MoireGeometry, moire_matrix, twist_angle, cell_coordinates, rigid_disregistry
include("Potential.jl")     # the D3 stacking potential: VdV_fast, StackingPotential, Interface, hessian, stiffness
include("Supercells.jl")    # the modes, grid and rigid disregistry of a cell or supercell; transfer_modes
include("Workspaces.jl")    # Workspace, WorkspaceC3, to_grid!, from_grid!, stacking_energy!
include("Harmonic.jl")      # the harmonic model: coupling matrices, DIIS damping, LBFGS change of variables
include("DIIS.jl")          # MixerDIIS, mix!, get_error
include("Relax.jl")         # relax_moire, minimize_lbfgs, check_gradient
include("Utilities.jl")     # extrapolate, print_params, coef_rows, field_synthesizer

# Internals that packages building on MoireRelax use (reference, Building on MoireRelax): declared public, not exported
@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :harmonics, :series, :series_value, :shell, :cell_modes, :grid_index, :cell_disregistry,
              :supercell_matrix, :check_modes, :sincos2pi, :CHUNK, :nchunks, :chunk, :before_fft,
              :default_fft_threads))
end

include("Precompile.jl")    # the workload that runs while the package is precompiled

end # module
