func.func @distance_2d_constant(%A: memref<3x3xf32>, %B: memref<3x2xf32>) {
  %c0 = arith.constant 0.0 : f32
  affine.for %i = 0 to 3 {
    affine.for %j = 0 to 3 {
      affine.store %c0, %A[%i, %j] : memref<3x3xf32>
    }
  }
  affine.for %i = 0 to 3 {
    affine.for %j = 0 to 2 {
      %x = affine.load %A[%i, %j + 1] : memref<3x3xf32>
      affine.store %x, %B[%i, %j] : memref<3x2xf32>
    }
  }
  return
}
