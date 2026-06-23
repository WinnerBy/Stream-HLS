#include "streamhls/Analysis/Polyhedral/PolyhedralIslEvidence.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralFlowWawDiagnostics.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"

using namespace mlir::streamhls::polyhedral;

void mlir::streamhls::polyhedral::recordTextReparseFallback(
    PolyhedralIslEvidenceSummary &summary, llvm::StringRef category,
    llvm::StringRef reason) {
  ++summary.textReparseFallbackCount;
  if (category == "distance")
    ++summary.textReparseFallbackDistanceCount;
  else if (category == "waw")
    ++summary.textReparseFallbackWawCount;
  else if (category == "footprint")
    ++summary.textReparseFallbackFootprintCount;
  if (!reason.empty() && summary.fallbackReasons.size() < 8)
    summary.fallbackReasons.push_back(
        (category + ":" + reason).str());
}

#if STREAMHLS_ENABLE_POLYHEDRAL

#include "streamhls/Analysis/Polyhedral/IslConversion.h"

#include "isl/ctx.h"
#include "isl/map.h"

namespace {

static bool isAvailableRelationText(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static isl_map *readIslMapFromText(isl_ctx *ctx, llvm::StringRef text) {
  if (!isAvailableRelationText(text))
    return nullptr;
  return isl_map_read_from_str(ctx, text.str().c_str());
}

} // namespace

isl_map *mlir::streamhls::polyhedral::resolveAccessRelationMap(
    const PolyhedralAccess &access, isl_ctx *ctx,
    PolyhedralIslEvidenceSummary *summary, llvm::StringRef consumer) {
  if (access.islRelationMap.isValid())
    return access.islRelationMap.copy();
  llvm::StringRef relText = access.islRelationText;
  if (!isAvailableRelationText(relText))
    relText = access.relationText;
  if (!isAvailableRelationText(relText))
    return nullptr;
  if (summary)
    recordTextReparseFallback(
        *summary, consumer.empty() ? "access" : consumer,
        "access relation text reparse for " + consumer.str());
  return readIslMapFromText(ctx, relText);
}

#else

isl_map *mlir::streamhls::polyhedral::resolveAccessRelationMap(
    const PolyhedralAccess &, isl_ctx *, PolyhedralIslEvidenceSummary *,
    llvm::StringRef) {
  return nullptr;
}

#endif

void mlir::streamhls::polyhedral::finalizeIslEvidenceSummary(
    PolyhedralScop &scop) {
  PolyhedralIslEvidenceSummary &summary = scop.islEvidenceSummary;
  summary.liveIslDependenceMapCount = 0;
  summary.liveIslFootprintSetCount = 0;
  summary.liveIslWawRelationCount = 0;
  summary.liveIslFlowWawMapCount = 0;

  for (const PolyhedralDependenceFact &fact : scop.dependenceFacts) {
    if (fact.relationMap.isValid())
      ++summary.liveIslDependenceMapCount;
  }
  for (const PolyhedralAccessFootprint &fp : scop.accessFootprints) {
    if (fp.footprintSet.isValid())
      ++summary.liveIslFootprintSetCount;
  }
  summary.liveIslScheduleMapAvailable = scop.derivedScheduleMap.isValid();
  for (const PolyhedralWawDiagnostic &diag : scop.wawDiagnostics) {
    if (diag.relationMap.isValid())
      ++summary.liveIslWawRelationCount;
  }
  for (const PolyhedralFlowWawDiagnostic &diag : scop.flowWawDiagnostics) {
    if (diag.flowDependenceMap.isValid())
      ++summary.liveIslFlowWawMapCount;
  }
}
