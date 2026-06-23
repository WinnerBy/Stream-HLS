func.func @partitioned_reads(%A: memref<4x2xf32>, %B: memref<4xf32>, %C: memref<4xf32>) {
  affine.for %i = 0 to 4 {
    %v0 = affine.load %A[%i, 0] : memref<4x2xf32>
    affine.store %v0, %B[%i] : memref<4xf32>
    %v1 = affine.load %A[%i, 1] : memref<4x2xf32>
    affine.store %v1, %C[%i] : memref<4xf32>
  }
  return
}
