#map_lt2 = affine_set<(d0) : (-d0 + 1 >= 0)>
#map_ge2 = affine_set<(d0) : (d0 - 2 >= 0)>
func.func @producer_consumer_missing_pair_order(%A: memref<4x4xf32>, %B: memref<4x4xf32>) {
  %c0 = arith.constant 0.0 : f32
  %c1 = arith.constant 1.0 : f32
  affine.for %i = 0 to 4 {
    affine.if #map_lt2(%i) {
      affine.store %c0, %A[%i, 0] : memref<4x4xf32>
    }
    affine.if #map_ge2(%i) {
      affine.store %c1, %A[%i, 1] : memref<4x4xf32>
    }
    %x = affine.load %A[%i, 0] : memref<4x4xf32>
    affine.store %x, %B[%i, 0] : memref<4x4xf32>
  }
  return
}
