#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_SCOP_BUILDER_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_SCOP_BUILDER_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralBuildOptions.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"

namespace mlir {
namespace streamhls {
namespace polyhedral {

class PolyhedralScopBuilder {
public:
  PolyhedralScop build(func::FuncOp func, llvm::StringRef stageName);
  PolyhedralScop build(func::FuncOp func, const PolyhedralBuildOptions &options);
};

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_SCOP_BUILDER_H
