#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_STMT_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_STMT_H

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIds.h"
#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

enum class StatementKind {
  AccessCentric,
  WriteRooted,
  AffineBlock,
  LoopNest,
  DFGNode,
  Unknown,
};

/// MLIR-derived placement metadata for original schedule tree construction.
struct PolyhedralScheduleSite {
  unsigned stmtId = 0;
  llvm::SmallVector<std::string, 6> loopIvNames;
  llvm::SmallVector<unsigned, 6> loopDepths;
  llvm::SmallVector<unsigned, 6> blockOrderPath;
  unsigned localOrder = 0;
  std::string scheduleSiteClass;
};

struct PolyhedralStmt {
  StmtId stmtId = 0;
  std::string name;
  std::string domainTupleName;
  StatementKind kind = StatementKind::Unknown;
  Operation *anchor = nullptr;
  Operation *rootOp = nullptr;
  Block *block = nullptr;
  llvm::SmallVector<affine::AffineForOp, 6> loopBand;
  llvm::SmallVector<AccessId, 8> accessInstanceIds;
  llvm::SmallVector<Operation *, 8> internalOps;
  std::string domainText;
  std::string scheduleText;
  std::string islDomainText;
  std::string islScheduleText;
  unsigned lexicalOrder = 0;
  PolyhedralScheduleSite scheduleSite;
};

const char *stringifyStatementKind(StatementKind kind);

// Backward-compatible alias used by earlier sidepath code.
using StmtKind = StatementKind;
inline const char *stringifyStmtKind(StatementKind kind) {
  return stringifyStatementKind(kind);
}

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_STMT_H
