#gt0 = affine_set<(d0) : (d0 - 1 >= 0)>
func.func @reduction_guarded_update(%acc: memref<1xf32>, %in: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  affine.for %i = 0 to 4 {
    affine.if #gt0(%i) {
      %old = affine.load %acc[%c0] : memref<1xf32>
      %x = affine.load %in[%i] : memref<4xf32>
      %new = arith.addf %old, %x : f32
      affine.store %new, %acc[%c0] : memref<1xf32>
    }
  }
  return
}
