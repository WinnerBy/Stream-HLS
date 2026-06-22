// Symbolic stride prevents a complete constant distance vector from ISL equalities.
func.func @distance_unknown(%A: memref<8xf32>, %stride: index) {
  %c0 = arith.constant 0.0 : f32
  affine.for %i = 0 to 8 {
    affine.store %c0, %A[%i] : memref<8xf32>
  }
  affine.for %i = 0 to 7 {
    %idx = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%i)[%stride]
    %x = affine.load %A[%idx] : memref<8xf32>
    affine.store %x, %A[%i] : memref<8xf32>
  }
  return
}
