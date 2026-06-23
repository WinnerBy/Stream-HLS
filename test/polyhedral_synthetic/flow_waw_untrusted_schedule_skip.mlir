#lt4 = affine_set<(d0) : (-d0 + 3 >= 0)>
#ge4 = affine_set<(d0) : (d0 - 4 >= 0)>
func.func @flow_waw_untrusted_schedule_skip(%A: memref<8xf32>) {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1.0 : f32
  affine.for %i = 0 to 8 {
    affine.if #lt4(%i) {
      affine.store %c0, %A[%i] : memref<8xf32>
    }
    affine.if #ge4(%i) {
      affine.store %c1, %A[%i] : memref<8xf32>
    }
  }
  return
}
