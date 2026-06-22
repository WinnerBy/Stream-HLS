func.func @raw_pc(%A: memref<4xf32>, %B: memref<4xf32>) {
  %c0 = arith.constant 0.0 : f32
  affine.for %i = 0 to 4 {
    affine.store %c0, %A[%i] : memref<4xf32>
    %x = affine.load %A[%i] : memref<4xf32>
    affine.store %x, %B[%i] : memref<4xf32>
  }
  return
}
