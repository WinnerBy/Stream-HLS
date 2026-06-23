#map_ge1 = affine_set<(d0) : (d0 - 1 >= 0)>
func.func @guarded_positive_index(%A: memref<8xf32>) {
  affine.for %i = 0 to 8 {
    affine.if #map_ge1(%i) {
      %v = affine.load %A[%i] : memref<8xf32>
    }
  }
  return
}
