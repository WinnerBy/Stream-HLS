func.func @producer_consumer_order_schedule_tree(%A: memref<8xf32>, %B: memref<8xf32>) {
  %c0 = arith.constant 0.0 : f32
  affine.for %i = 0 to 8 {
    affine.store %c0, %A[%i] : memref<8xf32>
    %x = affine.load %A[%i] : memref<8xf32>
    affine.store %x, %B[%i] : memref<8xf32>
  }
  return
}
