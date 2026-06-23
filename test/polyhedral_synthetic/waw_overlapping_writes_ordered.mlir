func.func @waw_overlapping_writes_ordered(%A: memref<8xf32>) {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1.0 : f32
  affine.for %i = 0 to 8 {
    affine.store %c0, %A[%i] : memref<8xf32>
  }
  affine.for %i = 0 to 8 {
    affine.store %c1, %A[%i] : memref<8xf32>
  }
  return
}
