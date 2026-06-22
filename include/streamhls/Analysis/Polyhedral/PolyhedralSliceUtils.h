#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_SLICE_UTILS_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_SLICE_UTILS_H

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
class Operation;

namespace streamhls {
namespace polyhedral {

struct BackwardSliceResult {
  bool success = false;
  bool usedFallback = false;
  llvm::SmallVector<Operation *, 8> internalOps;
  llvm::SmallVector<Operation *, 8> loadOps;
};

BackwardSliceResult collectConservativeBackwardSlice(affine::AffineStoreOp storeOp);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_SLICE_UTILS_H
