#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ACCESS_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ACCESS_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIds.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

enum class AccessKind {
  Read,
  MustWrite,
  MayWrite,
};

enum class GuardKind {
  None,
  AffineIf,
  Unknown,
};

struct PolyhedralAccess {
  AccessId accessId = 0;
  StmtId stmtId = 0;
  MemRefId memrefId = 0;
  unsigned originalOpId = 0;
  unsigned accessInstanceId = 0;
  Operation *op = nullptr;
  Value memref;
  AccessKind kind = AccessKind::Read;
  GuardKind guardKind = GuardKind::None;
  std::string accessTupleName;
  std::string affineMapText;
  std::string domainText;
  std::string effectiveDomainText;
  std::string relationText;
  std::string islRelationText;
  std::string sharedLoadDiagnostic;
  llvm::SmallVector<std::string, 4> symbolNames;
};

const char *stringifyAccessKind(AccessKind kind);
const char *stringifyGuardKind(GuardKind kind);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ACCESS_H
