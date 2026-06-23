#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_FLOW_WAW_DIAGNOSTICS_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_FLOW_WAW_DIAGNOSTICS_H

#include "streamhls/Analysis/Polyhedral/IslObjectOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"

#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

class IslCtxOwner;
struct PolyhedralBuildOptions;
struct PolyhedralScop;

enum class PolyhedralFlowWawStatus {
  Disabled,
  SkippedUntrustedSchedule,
  SkippedComplexityGuard,
  ProvenExists,
  ProvenEmpty,
  Timeout,
  Unsupported,
  Error,
};

const char *stringifyFlowWawStatus(PolyhedralFlowWawStatus status);

struct PolyhedralFlowWawDiagnostic {
  unsigned flowWawId = 0;
  PolyhedralFlowWawStatus status = PolyhedralFlowWawStatus::Disabled;
  std::string reason;
  std::string scheduleSource;
  std::string flowDependenceText;
#if STREAMHLS_ENABLE_POLYHEDRAL
  OwnedIslUnionMap flowDependenceMap;
#endif
  unsigned relatedStructuralWawCount = 0;
  unsigned relatedStructuralWawId = 0;
  std::string evidenceConsistency;
  std::string dependenceKindV2;
  std::string dependenceCertainty;
  std::string dependenceSource;
  bool liveRelationAvailable = false;
  std::string proofStatusV2;
  llvm::SmallVector<PolyhedralEvidenceRef, 4> evidenceRefs;
};

struct PolyhedralFlowWawSummary {
  bool enabled = false;
  unsigned attemptedCount = 0;
  unsigned provenExistsCount = 0;
  unsigned provenEmptyCount = 0;
  unsigned timeoutCount = 0;
  unsigned unsupportedCount = 0;
  unsigned skippedUntrustedScheduleCount = 0;
  unsigned skippedComplexityGuardCount = 0;
  unsigned disagreementCount = 0;
};

void buildFlowWawDiagnostics(const PolyhedralScop &scop,
                             const PolyhedralBuildOptions &options,
                             PolyhedralScop &outScop, IslCtxOwner &ctxOwner);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_FLOW_WAW_DIAGNOSTICS_H
