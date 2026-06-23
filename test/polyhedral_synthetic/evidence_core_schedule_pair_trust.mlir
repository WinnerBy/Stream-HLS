func.func @evidence_core_schedule_pair_trust(%A: memref<8xf32>, %B: memref<8xf32>, %C: memref<8xf32>) {
  affine.for %i = 0 to 8 {
    %v = affine.load %A[%i] : memref<8xf32>
    affine.store %v, %B[%i] : memref<8xf32>
  }
  affine.for %i = 0 to 8 {
    %v = affine.load %B[%i] : memref<8xf32>
    affine.store %v, %C[%i] : memref<8xf32>
  }
  return
}
