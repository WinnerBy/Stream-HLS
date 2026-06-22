#map = affine_set<(d0) : (d0 >= 0, -d0 + 3 >= 0)>
func.func @footprint_unknown(%A: memref<4xf32>, %B: memref<4xf32>) {
  affine.for %i = 0 to 4 {
    affine.if #map(%i) {
      %v = affine.load %A[%i] : memref<4xf32>
      affine.store %v, %B[%i] : memref<4xf32>
    }
  }
  return
}
