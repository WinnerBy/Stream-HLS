func.func @reduction_symbolic_distance(%acc: memref<1xf32>, %in: memref<32xf32>, %N: index) {
  %c0 = arith.constant 0 : index
  affine.for %i = 0 to %N {
    %old = affine.load %acc[%c0] : memref<1xf32>
    %x = affine.load %in[%i] : memref<32xf32>
    %new = arith.addf %old, %x : f32
    affine.store %new, %acc[%c0] : memref<1xf32>
  }
  return
}
