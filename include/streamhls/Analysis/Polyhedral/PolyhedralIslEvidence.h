#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_EVIDENCE_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_EVIDENCE_H

#include "streamhls/Analysis/Polyhedral/IslObjectOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
struct isl_ctx;
struct isl_map;
struct isl_union_map;
#endif

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralScop;

struct PolyhedralIslEvidenceSummary {
  unsigned liveIslDependenceMapCount = 0;
  unsigned liveIslFootprintSetCount = 0;
  bool liveIslScheduleMapAvailable = false;
  unsigned liveIslWawRelationCount = 0;
  unsigned liveIslFlowWawMapCount = 0;
  unsigned textReparseFallbackCount = 0;
  unsigned textReparseFallbackDistanceCount = 0;
  unsigned textReparseFallbackWawCount = 0;
  unsigned textReparseFallbackFootprintCount = 0;
  llvm::SmallVector<std::string, 8> fallbackReasons;
};

void recordTextReparseFallback(PolyhedralIslEvidenceSummary &summary,
                               llvm::StringRef category,
                               llvm::StringRef reason);

void finalizeIslEvidenceSummary(PolyhedralScop &scop);

#if STREAMHLS_ENABLE_POLYHEDRAL
isl_map *resolveAccessRelationMap(const PolyhedralAccess &access, isl_ctx *ctx,
                                  PolyhedralIslEvidenceSummary *summary,
                                  llvm::StringRef consumer);
#endif

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_EVIDENCE_H
