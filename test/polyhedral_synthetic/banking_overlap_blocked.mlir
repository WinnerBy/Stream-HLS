func.func @banking_overlap_blocked(%A: memref<4xf32>) {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1.0 : f32
  affine.for %i = 0 to 4 {
    affine.store %c0, %A[%i] : memref<4xf32>
    affine.store %c1, %A[%i] : memref<4xf32>
  }
  return
}
