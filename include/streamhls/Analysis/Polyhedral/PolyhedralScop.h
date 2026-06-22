#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_SCOP_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_SCOP_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"
#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralScop {
  func::FuncOp func;
  std::string functionName;
  std::string stageName;
  std::string groupingMode;
  unsigned affineForCount = 0;
  unsigned affineLoadCount = 0;
  unsigned affineStoreCount = 0;
  unsigned writeRootedStmtCount = 0;
  unsigned affineBlockStmtCount = 0;
  unsigned accessCentricStmtCount = 0;
  llvm::SmallVector<Value, 8> memrefs;
  llvm::SmallVector<PolyhedralStmt, 8> statements;
  llvm::SmallVector<PolyhedralAccess, 16> accesses;

  std::string unionDomainText;
  std::string readUnionMapText;
  std::string writeUnionMapText;
  std::string scheduleUnionMapText;
  std::string islUnionDomainText;
  std::string islReadUnionMapText;
  std::string islWriteUnionMapText;
  std::string islScheduleUnionMapText;
};

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_SCOP_H
