func.func @guarded_unsupported(%A: memref<8xf32>, %N: index) {
  affine.for %i = 0 to 8 {
    %cond = arith.cmpi slt, %i, %N : index
    scf.if %cond {
      %v = affine.load %A[%i] : memref<8xf32>
    }
  }
  return
}
