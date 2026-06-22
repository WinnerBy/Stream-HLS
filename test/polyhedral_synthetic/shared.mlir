func.func @shared_load(%A: memref<4xf32>, %B: memref<4xf32>, %C: memref<4xf32>) {
  affine.for %i = 0 to 4 {
    %v = affine.load %A[%i] : memref<4xf32>
    affine.store %v, %B[%i] : memref<4xf32>
    affine.store %v, %C[%i] : memref<4xf32>
  }
  return
}
