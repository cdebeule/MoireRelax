# Changes

## Unreleased

- a new example, `examples/trilayer_field.jl` (pull request #14), described in `examples/README.md`: a twisted
  trilayer of R-stacked MoS2 in a perpendicular electric field, with its polarization, field sweeps and the sliding of
  the outer layers; the environment of the examples gains JLD2

## 0.2.1

Faster grid loops and LBFGS, the same results (from pull request #13, on 0.2). A 400-shell relaxation of twisted
bilayer graphene takes about 30% less time with 8 threads and 20% less with one (on the test computer of the
reference):

- `sincos2pi`: the sine and cosine of $2\pi s$ without branches (an exact reduction of $s$ and openlibm's kernels,
  within 2 ulp), used by `harmonics`, so that the grid loops of `stacking_energy!` vectorize
- the grid loops run over chunks of consecutive points (at most 512, at least one per thread while a chunk keeps
  64), each a `@simd ivdep` loop
- `minimize_lbfgs` runs Optim's LBFGS iterations (its defaults, Hager–Zhang line search, restarts and stopping rules)
  in a loop of its own without Optim's copies of every vector, and returns an `LBFGSResult` on which Optim's
  accessors work; with keywords for `Optim.Options`, Optim runs as before
- LineSearches is a direct dependency (it came with Optim already)

## 0.2.0

Faster threaded evaluation, FFT plans in about a millisecond, a simpler way to pass the stacking potential, and
updated documentation and examples. Breaking:

- `ws.N` is the tuple `(N1, N2)` for every workspace (it was a number for some): scripts that used it as a number
  need `ws.N[1]` or `prod(ws.N)`.
- `relax_moire` throws a `DimensionMismatch` for a geometry that is not on the modes of the workspace (a geometry of
  another workspace with as many modes, e.g. another supercell, gave wrong energies without an error).
- `to_grid!`, `scalar_to_grid!`, `from_grid!` and `stacking_energy!` take `Workspace` and `WorkspaceC3` only.

Other changes:

- defaults: `FFTW.ESTIMATE` plans (was `MEASURE`), threaded FFTs on grids of at least 180 points per direction (up
  to 8 threads, `fft_threads`), and LBFGS history `m = 5` (was 10)
- threaded FFTs are safe while other relaxations run: Polyester's tasks are put to sleep only when all of them could
  first be reserved
- new: `StackingPotential`, `Interface` and `layer_compliances`; `transfer_modes` expands a C3 solution to its stars;
  workspaces and geometries print a one-line summary; the internals that MoireRelaxBuckling uses are declared
  `public` (Julia 1.11 and later)
- dependencies: PolyesterWeave and ThreadingUtilities (already dependencies of Polyester) are direct ones; an
  environment that loads MoireRelax from its folder needs `Pkg.resolve()` once
- E_el and E_V separately can differ from earlier runs by a few 1e-7 meV/cell (the total by about 1e-12): different
  iterates that meet the same convergence criterion

## 0.1.0

The first public version.
