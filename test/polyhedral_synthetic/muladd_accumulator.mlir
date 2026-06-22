func.func @muladd_acc(%A: memref<4x4xf32>, %B: memref<4x4xf32>, %C: memref<4x4xf32>) {
  affine.for %i = 0 to 4 {
    affine.for %j = 0 to 4 {
      affine.for %k = 0 to 4 {
        %old = affine.load %C[%i, %j] : memref<4x4xf32>
        %a = affine.load %A[%i, %k] : memref<4x4xf32>
        %b = affine.load %B[%k, %j] : memref<4x4xf32>
        %prod = arith.mulf %a, %b : f32
        %new = arith.addf %old, %prod : f32
        affine.store %new, %C[%i, %j] : memref<4x4xf32>
      }
    }
  }
  return
}
