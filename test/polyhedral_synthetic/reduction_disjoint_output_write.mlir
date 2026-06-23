func.func @reduction_disjoint_output_write(%acc: memref<4xf32>, %in: memref<4xf32>, %out: memref<4xf32>) {
  affine.for %i = 0 to 4 {
    %old = affine.load %acc[%i] : memref<4xf32>
    %x = affine.load %in[%i] : memref<4xf32>
    %new = arith.addf %old, %x : f32
    affine.store %new, %acc[%i] : memref<4xf32>
  }
  %c0 = arith.constant 0.0 : f32
  affine.for %i = 0 to 4 {
    affine.store %c0, %out[%i] : memref<4xf32>
  }
  return
}
