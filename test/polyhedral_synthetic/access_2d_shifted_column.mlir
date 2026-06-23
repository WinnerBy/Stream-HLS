func.func @access_2d_shifted_column(%A: memref<4x4xf32>) {
  %c0 = arith.constant 0.0 : f32
  affine.for %i = 0 to 4 {
    affine.for %j = 0 to 3 {
      affine.store %c0, %A[%i, %j] : memref<4x4xf32>
      affine.store %c0, %A[%i, %j + 1] : memref<4x4xf32>
    }
  }
  return
}
