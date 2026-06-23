func.func @banking_2d_column_partition(%A: memref<4x2xf32>) {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1.0 : f32
  affine.for %i = 0 to 4 {
    affine.store %c0, %A[%i, 0] : memref<4x2xf32>
  }
  affine.for %i = 0 to 4 {
    affine.store %c1, %A[%i, 1] : memref<4x2xf32>
  }
  return
}
