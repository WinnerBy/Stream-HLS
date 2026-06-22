#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_STMT_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_STMT_H

#include "mlir/IR/Operation.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIds.h"
#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

enum class StmtKind {
  AccessCentric,
  LoopNest,
  DFGNode,
  Unknown,
};

struct PolyhedralStmt {
  StmtId stmtId = 0;
  std::string name;
  Operation *anchor = nullptr;
  StmtKind kind = StmtKind::AccessCentric;
  llvm::SmallVector<AccessId, 4> accessIds;
  std::string domainText;
  std::string scheduleText;
};

const char *stringifyStmtKind(StmtKind kind);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_STMT_H
