#map_ge1 = affine_set<(d0) : (d0 - 1 >= 0)>
func.func @guarded_2d_slice(%A: memref<4x2xf32>) {
  affine.for %i = 0 to 4 {
    affine.if #map_ge1(%i) {
      %v = affine.load %A[%i, 0] : memref<4x2xf32>
    }
  }
  return
}
