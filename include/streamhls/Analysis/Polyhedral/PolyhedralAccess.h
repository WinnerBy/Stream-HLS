#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ACCESS_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ACCESS_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "streamhls/Analysis/Polyhedral/IslObjectOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIds.h"

#include <optional>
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

enum class GuardToDomainStatus {
  NotGuarded,
  Converted,
  UnsupportedNonAffine,
  OperandMappingFailed,
  LocalOrFloordivUnsupported,
  RelationUnavailable,
  Unknown,
};

/// Registry entry for one original MLIR affine.load/store op.
struct PolyhedralOriginalAccess {
  unsigned originalOpId = 0;
  Operation *op = nullptr;
  Value memref;
  MemRefId memrefId = 0;
  AccessKind kind = AccessKind::Read;
  std::string opName;
  std::string locText;
  std::string affineMapText;
};

/// Per-statement memory access relation instance.
struct PolyhedralAccess {
  AccessId accessInstanceId = 0;
  unsigned originalOpId = 0;
  StmtId stmtId = 0;
  MemRefId memrefId = 0;
  Operation *op = nullptr;
  Value memref;
  AccessKind kind = AccessKind::Read;
  GuardKind guardKind = GuardKind::None;
  GuardToDomainStatus guardToDomainStatus = GuardToDomainStatus::NotGuarded;
  std::string guardToDomainReason;
  std::string accessTupleName;
  std::string affineMapText;
  std::string domainText;
  std::string effectiveDomainText;
  std::string relationText;
  std::string islRelationText;
#if STREAMHLS_ENABLE_POLYHEDRAL
  OwnedIslMap islRelationMap;
#endif
  bool isClonedInstance = false;
  std::optional<unsigned> clonedFromAccessInstanceId;
  llvm::SmallVector<std::string, 4> symbolNames;
};

const char *stringifyAccessKind(AccessKind kind);
const char *stringifyGuardKind(GuardKind kind);
const char *stringifyGuardToDomainStatus(GuardToDomainStatus status);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ACCESS_H
