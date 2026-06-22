#map = affine_set<(d0) : (d0 >= 0, -d0 + 3 >= 0)>
func.func @symbol_bound(%A: memref<?xf32>, %B: memref<?xf32>, %N: index) {
  affine.for %i = 0 to %N {
    %v = affine.load %A[%i] : memref<?xf32>
    affine.store %v, %B[%i] : memref<?xf32>
  }
  return
}
