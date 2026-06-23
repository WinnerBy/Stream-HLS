#lt_half = affine_set<(d0)[s0] : (-d0 + s0 - 1 >= 0)>
#ge_half = affine_set<(d0)[s0] : (d0 - s0 >= 0)>
func.func @guarded_2d_disjoint_writes_symbol(%A: memref<?x?xf32>, %N: index) {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1.0 : f32
  affine.for %i = 0 to %N {
    affine.if #lt_half(%i)[%N] {
      affine.store %c0, %A[%i, 0] : memref<?x?xf32>
    }
    affine.if #ge_half(%i)[%N] {
      affine.store %c1, %A[%i, 1] : memref<?x?xf32>
    }
  }
  return
}
