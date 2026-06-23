func.func @access_2d_diagonal(%A: memref<4x4xf32>) {
  %c0 = arith.constant 0.0 : f32
  affine.for %i = 0 to 4 {
    affine.store %c0, %A[%i, %i] : memref<4x4xf32>
  }
  return
}
