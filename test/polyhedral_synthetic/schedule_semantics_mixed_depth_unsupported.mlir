func.func @schedule_semantics_mixed_depth_unsupported(%A: memref<4x4xf32>) {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1.0 : f32
  %c2 = arith.constant 2.0 : f32
  affine.for %i = 0 to 4 {
    affine.store %c0, %A[%i, 0] : memref<4x4xf32>
    affine.for %j = 0 to 4 {
      affine.store %c1, %A[%i, %j] : memref<4x4xf32>
    }
    affine.store %c2, %A[%i, 1] : memref<4x4xf32>
  }
  return
}
