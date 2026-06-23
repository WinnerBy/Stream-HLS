#map_le5 = affine_set<(d0) : (-d0 + 5 >= 0)>
func.func @guarded_upper_bound(%A: memref<8xf32>) {
  affine.for %i = 0 to 8 {
    affine.if #map_le5(%i) {
      %v = affine.load %A[%i] : memref<8xf32>
    }
  }
  return
}
