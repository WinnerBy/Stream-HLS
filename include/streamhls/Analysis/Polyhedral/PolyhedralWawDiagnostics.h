#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_WAW_DIAGNOSTICS_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_WAW_DIAGNOSTICS_H

#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"
#include "streamhls/Analysis/Polyhedral/IslObjectOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceFact.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"

#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

class IslCtxOwner;
struct PolyhedralScop;

enum class PolyhedralWawStatus {
  Exists,
  Empty,
  Unknown,
  SuppressedByDisjointFootprint,
};

enum class PolyhedralWawScheduleFilter {
  None,
  LexicalStmtOrder,
  IslScheduleLexLt,
  SameStmtUnknown,
  Unknown,
};

const char *stringifyWawStatus(PolyhedralWawStatus status);
const char *stringifyWawScheduleFilter(PolyhedralWawScheduleFilter filter);

struct PolyhedralWawDiagnostic {
  unsigned wawId = 0;
  unsigned srcAccessInstanceId = 0;
  unsigned dstAccessInstanceId = 0;
  unsigned srcStmtId = 0;
  unsigned dstStmtId = 0;
  int memrefId = -1;
  PolyhedralWawStatus status = PolyhedralWawStatus::Unknown;
  PolyhedralWawScheduleFilter scheduleFilter = PolyhedralWawScheduleFilter::Unknown;
  std::string relationText;
#if STREAMHLS_ENABLE_POLYHEDRAL
  OwnedIslMap relationMap;
#endif
  std::string reason;
  std::string proofStatus;
  std::string proofStatusV2;
  std::string missingEvidence;
  std::string proofObligation;
  std::string scheduleSource;
  std::string dependenceKindV2;
  std::string dependenceCertainty;
  std::string dependenceSource;
  bool liveRelationAvailable = false;
  int scheduleTrustId = -1;
  llvm::SmallVector<PolyhedralEvidenceRef, 4> evidenceRefs;
};

struct PolyhedralWawDiagnosticsSummary {
  unsigned wawRelationExistsCount = 0;
  unsigned wawRelationEmptyCount = 0;
  unsigned wawRelationUnknownCount = 0;
  unsigned wawScheduleFilteredCount = 0;
  unsigned wawSuppressedByDisjointFootprintCount = 0;
  unsigned nestedGuardConvertedCount = 0;
  unsigned symbolGuardConvertedCount = 0;
  unsigned symbolicDistanceEdgeCount = 0;
  unsigned originalScheduleAvailableCount = 0;
  unsigned wawScheduleSourceIslScheduleCount = 0;
  unsigned wawScheduleSourceLegacyCount = 0;
  unsigned wawResolvedByOriginalScheduleCount = 0;
  unsigned wawSameStatementResolvedCount = 0;
  unsigned wawScheduleOrderEmptyCount = 0;
  unsigned wawScheduleOrderUnknownCount = 0;
};

void buildScheduleFilteredWawDiagnostics(
    PolyhedralScop &scop, IslCtxOwner &ctxOwner,
    llvm::SmallVectorImpl<PolyhedralDependenceFact> *outFacts);

bool memrefHasScheduleFilteredWawHazard(const PolyhedralScop &scop,
                                        unsigned memrefId);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_WAW_DIAGNOSTICS_H
