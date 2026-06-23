#ge1 = affine_set<(d0) : (d0 - 1 >= 0)>
#le5 = affine_set<(d0) : (-d0 + 5 >= 0)>
func.func @nested_affine_guards(%A: memref<8xf32>) {
  affine.for %i = 0 to 8 {
    affine.if #ge1(%i) {
      affine.if #le5(%i) {
        %v = affine.load %A[%i] : memref<8xf32>
      }
    }
  }
  return
}
