#map = affine_set<(d0) : (d0 >= 0, -d0 + 3 >= 0)>
func.func @guarded_acc(%acc: memref<4xf32>, %in: memref<4xf32>) {
  affine.for %i = 0 to 4 {
    affine.if #map(%i) {
      %old = affine.load %acc[%i] : memref<4xf32>
      %x = affine.load %in[%i] : memref<4xf32>
      %new = arith.addf %old, %x : f32
      affine.store %new, %acc[%i] : memref<4xf32>
    }
  }
  return
}
