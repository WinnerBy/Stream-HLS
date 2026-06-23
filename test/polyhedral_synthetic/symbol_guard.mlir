#guard = affine_set<(d0)[s0] : (-d0 + s0 - 1 >= 0)>
func.func @symbol_guard(%A: memref<?xf32>, %N: index) {
  affine.for %i = 0 to %N {
    affine.if #guard(%i)[%N] {
      %v = affine.load %A[%i] : memref<?xf32>
    }
  }
  return
}
