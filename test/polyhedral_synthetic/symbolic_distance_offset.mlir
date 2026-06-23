#offset = affine_map<(d0)[s0] -> (d0 + s0)>
func.func @symbolic_distance_offset(%A: memref<32xf32>, %B: memref<32xf32>, %off: index) {
  %c0 = arith.constant 0.0 : f32
  affine.for %i = 0 to 32 {
    affine.store %c0, %A[%i] : memref<32xf32>
  }
  affine.for %j = 0 to 32 {
    %idx = affine.apply #offset(%j)[%off]
    %x = affine.load %A[%idx] : memref<32xf32>
    affine.store %x, %B[%j] : memref<32xf32>
  }
  return
}
