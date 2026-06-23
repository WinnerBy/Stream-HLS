func.func @banking_2d_row_partition(%A: memref<2x4xf32>) {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1.0 : f32
  affine.for %i = 0 to 4 {
    affine.store %c0, %A[0, %i] : memref<2x4xf32>
  }
  affine.for %i = 0 to 4 {
    affine.store %c1, %A[1, %i] : memref<2x4xf32>
  }
  return
}
