func.func @banking_symbolic_bounds(%A: memref<32x2xf32>, %N: index) {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1.0 : f32
  affine.for %i = 0 to %N {
    affine.store %c0, %A[%i, 0] : memref<32x2xf32>
    affine.store %c1, %A[%i, 1] : memref<32x2xf32>
  }
  return
}
