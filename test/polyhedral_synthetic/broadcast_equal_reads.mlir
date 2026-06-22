func.func @broadcast_equal_reads(%A: memref<4xf32>, %B: memref<4xf32>, %C: memref<4xf32>) {
  affine.for %i = 0 to 4 {
    %v0 = affine.load %A[%i] : memref<4xf32>
    affine.store %v0, %B[%i] : memref<4xf32>
    %v1 = affine.load %A[%i] : memref<4xf32>
    affine.store %v1, %C[%i] : memref<4xf32>
  }
  return
}
