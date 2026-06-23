#include "streamhls/Analysis/Polyhedral/PolyhedralFlowWawDiagnostics.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralBuildOptions.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIslEvidence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScheduleTree.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"

#include "llvm/ADT/StringRef.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/ctx.h"
#include "isl/map.h"
#include "isl/flow.h"
#include "isl/union_map.h"
#endif

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyFlowWawStatus(
    PolyhedralFlowWawStatus status) {
  switch (status) {
  case PolyhedralFlowWawStatus::Disabled:
    return "disabled";
  case PolyhedralFlowWawStatus::SkippedUntrustedSchedule:
    return "skipped_untrusted_schedule";
  case PolyhedralFlowWawStatus::SkippedComplexityGuard:
    return "skipped_complexity_guard";
  case PolyhedralFlowWawStatus::ProvenExists:
    return "proven_exists";
  case PolyhedralFlowWawStatus::ProvenEmpty:
    return "proven_empty";
  case PolyhedralFlowWawStatus::Timeout:
    return "timeout";
  case PolyhedralFlowWawStatus::Unsupported:
    return "unsupported";
  case PolyhedralFlowWawStatus::Error:
    return "error";
  }
  return "error";
}

namespace {

static constexpr unsigned kMaxStatementCount = 12;
static constexpr unsigned kMaxWriteInstances = 16;
static constexpr unsigned kMaxDomainDims = 8;
static constexpr unsigned kMaxIslOperations = 200000;

static bool isAvailableRelationText(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static void appendScopLevelDiagnostic(
    PolyhedralScop &scop, PolyhedralFlowWawStatus status, llvm::StringRef reason,
    llvm::StringRef scheduleSource = "", llvm::StringRef flowText = "") {
  PolyhedralFlowWawDiagnostic diag;
  diag.flowWawId = scop.flowWawDiagnostics.size();
  diag.status = status;
  diag.reason = reason.str();
  if (!scheduleSource.empty())
    diag.scheduleSource = scheduleSource.str();
  if (!flowText.empty())
    diag.flowDependenceText = flowText.str();
  scop.flowWawDiagnostics.push_back(std::move(diag));
}

static void updateSummaryForStatus(PolyhedralFlowWawSummary &summary,
                                   PolyhedralFlowWawStatus status) {
  switch (status) {
  case PolyhedralFlowWawStatus::ProvenExists:
    ++summary.provenExistsCount;
    break;
  case PolyhedralFlowWawStatus::ProvenEmpty:
    ++summary.provenEmptyCount;
    break;
  case PolyhedralFlowWawStatus::Timeout:
    ++summary.timeoutCount;
    break;
  case PolyhedralFlowWawStatus::Unsupported:
    ++summary.unsupportedCount;
    break;
  case PolyhedralFlowWawStatus::SkippedUntrustedSchedule:
    ++summary.skippedUntrustedScheduleCount;
    break;
  case PolyhedralFlowWawStatus::SkippedComplexityGuard:
    ++summary.skippedComplexityGuardCount;
    break;
  default:
    break;
  }
}

#if STREAMHLS_ENABLE_POLYHEDRAL

static std::string islUnionMapToString(isl_union_map *map) {
  if (!map)
    return unavailableIslText("null union map");
  char *cstr = isl_union_map_to_str(map);
  std::string result =
      cstr ? cstr : unavailableIslText("isl_union_map_to_str failed");
  free(cstr);
  return result;
}

static isl_union_map *readUnionMap(isl_ctx *ctx, llvm::StringRef text) {
  if (!isAvailableRelationText(text))
    return nullptr;
  return isl_union_map_read_from_str(ctx, text.str().c_str());
}

static isl_map *readIslMap(isl_ctx *ctx, llvm::StringRef text) {
  if (!isAvailableRelationText(text))
    return nullptr;
  return isl_map_read_from_str(ctx, text.str().c_str());
}

static unsigned maxDomainDimCount(const PolyhedralScop &scop) {
  unsigned maxDims = 0;
  for (const PolyhedralStmt &stmt : scop.statements) {
    unsigned dims = stmt.loopBand.size();
    if (dims > maxDims)
      maxDims = dims;
  }
  return maxDims;
}

static unsigned writeInstanceCount(const PolyhedralScop &scop) {
  unsigned count = 0;
  for (const PolyhedralAccess &access : scop.accessInstances) {
    if (access.kind == AccessKind::MustWrite)
      ++count;
  }
  return count;
}

static std::string checkComplexityGuard(const PolyhedralScop &scop) {
  if (scop.statements.size() > kMaxStatementCount)
    return "statement_count exceeds guard limit";
  unsigned writes = writeInstanceCount(scop);
  if (writes > kMaxWriteInstances)
    return "write_instance_count exceeds guard limit";
  if (maxDomainDimCount(scop) > kMaxDomainDims)
    return "domain_dim_count exceeds guard limit";
  if (!isAvailableRelationText(scop.islWriteUnionMapText))
    return "write union map unavailable";
  if (scop.islUnionWriteEntries == 0)
    return "write union map empty";
  return {};
}

static isl_union_map *computeStrictWawFlow(isl_ctx *ctx, isl_union_map *writeMap,
                                           isl_union_map *readMap,
                                           isl_union_map *scheduleMap,
                                           std::string &warning) {
  if (!writeMap) {
    warning = "write union map unavailable";
    return nullptr;
  }

  isl_union_access_info *accessInfo =
      isl_union_access_info_from_sink(isl_union_map_copy(writeMap));
  accessInfo = isl_union_access_info_set_must_source(
      accessInfo, isl_union_map_copy(writeMap));
  if (readMap)
    accessInfo =
        isl_union_access_info_set_may_source(accessInfo, isl_union_map_copy(readMap));
  if (scheduleMap)
    accessInfo = isl_union_access_info_set_schedule_map(
        accessInfo, isl_union_map_copy(scheduleMap));

  isl_union_flow *flow = isl_union_access_info_compute_flow(accessInfo);
  if (!flow) {
    warning = "isl_union_access_info_compute_flow failed";
    return nullptr;
  }

  isl_union_map *dep = isl_union_flow_get_must_dependence(flow);
  isl_union_flow_free(flow);
  if (!dep) {
    warning = "isl_union_flow_get_must_dependence failed";
    return nullptr;
  }
  return dep;
}

static isl_map *buildSameElementWriteRelation(isl_map *srcWrite,
                                              isl_map *dstWrite) {
  if (!srcWrite || !dstWrite)
    return nullptr;
  isl_map *dstRev = isl_map_reverse(isl_map_copy(dstWrite));
  if (!dstRev)
    return nullptr;
  return isl_map_apply_range(isl_map_copy(srcWrite), dstRev);
}

static bool unionMapIntersectsPair(isl_union_map *flowUnion, isl_map *pairMap) {
  if (!flowUnion || !pairMap)
    return false;
  isl_union_map *pairUnion = isl_union_map_from_map(isl_map_copy(pairMap));
  isl_union_map *intersection =
      isl_union_map_intersect(isl_union_map_copy(flowUnion), pairUnion);
  bool nonEmpty = intersection && !isl_union_map_is_empty(intersection);
  if (intersection)
    isl_union_map_free(intersection);
  return nonEmpty;
}

static std::string classifyEvidenceConsistency(bool flowAvailable,
                                               bool structuralExists,
                                               bool flowPairExists) {
  if (!flowAvailable)
    return "no_comparison";
  if (structuralExists && flowPairExists)
    return "agree_exists";
  if (!structuralExists && !flowPairExists)
    return "agree_empty";
  if (!structuralExists && flowPairExists)
    return "disagreement_flow_exists_structural_empty";
  return "disagreement_flow_empty_structural_exists";
}

#endif

} // namespace

void mlir::streamhls::polyhedral::buildFlowWawDiagnostics(
    const PolyhedralScop &scop, const PolyhedralBuildOptions &options,
    PolyhedralScop &outScop, IslCtxOwner &ctxOwner) {
  outScop.flowWawDiagnostics.clear();
  outScop.flowWawSummary = PolyhedralFlowWawSummary{};
  outScop.flowBasedWawEnabled = options.enableFlowWaw;
  outScop.flowBasedWawStatus = "disabled";

  if (!options.enableFlowWaw) {
    appendScopLevelDiagnostic(
        outScop, PolyhedralFlowWawStatus::Disabled,
        "flow-based WAW experiment disabled; pass enable-flow-waw to attempt");
    outScop.flowBasedWawStatus = stringifyFlowWawStatus(
        PolyhedralFlowWawStatus::Disabled);
    return;
  }

  outScop.flowWawSummary.enabled = true;
  ++outScop.flowWawSummary.attemptedCount;

#if !STREAMHLS_ENABLE_POLYHEDRAL
  appendScopLevelDiagnostic(
      outScop, PolyhedralFlowWawStatus::Unsupported,
      "STREAMHLS_ENABLE_POLYHEDRAL=OFF");
  outScop.flowBasedWawStatus =
      stringifyFlowWawStatus(PolyhedralFlowWawStatus::Unsupported);
  ++outScop.flowWawSummary.unsupportedCount;
  return;
#else
  if (!isScheduleTreeSemanticsFaithful(scop)) {
    appendScopLevelDiagnostic(
        outScop, PolyhedralFlowWawStatus::SkippedUntrustedSchedule,
        "schedule tree semantics not faithful; flow WAW requires trusted "
        "original schedule");
    outScop.flowBasedWawStatus = stringifyFlowWawStatus(
        PolyhedralFlowWawStatus::SkippedUntrustedSchedule);
    ++outScop.flowWawSummary.skippedUntrustedScheduleCount;
    return;
  }

  std::string guardReason = checkComplexityGuard(scop);
  if (!guardReason.empty()) {
    appendScopLevelDiagnostic(outScop,
                              PolyhedralFlowWawStatus::SkippedComplexityGuard,
                              guardReason);
    outScop.flowBasedWawStatus = stringifyFlowWawStatus(
        PolyhedralFlowWawStatus::SkippedComplexityGuard);
    ++outScop.flowWawSummary.skippedComplexityGuardCount;
    return;
  }

  isl_ctx *ctx = ctxOwner.get();
  if (!ctx) {
    appendScopLevelDiagnostic(outScop, PolyhedralFlowWawStatus::Error,
                              "isl_ctx unavailable");
    outScop.flowBasedWawStatus =
        stringifyFlowWawStatus(PolyhedralFlowWawStatus::Error);
    return;
  }

  unsigned previousMaxOps = isl_ctx_get_max_operations(ctx);
  isl_ctx_set_max_operations(ctx, kMaxIslOperations);
  isl_ctx_reset_error(ctx);

  llvm::StringRef scheduleSource;
  isl_union_map *scheduleMap = resolveDependenceScheduleMap(
      scop, ctxOwner, scheduleSource, &outScop.islEvidenceSummary);
  isl_union_map *writeMap =
      readUnionMap(ctx, scop.islWriteUnionMapText);
  isl_union_map *readMap = readUnionMap(ctx, scop.islReadUnionMapText);

  std::string warning;
  isl_union_map *flowDep = computeStrictWawFlow(ctx, writeMap, readMap,
                                                scheduleMap, warning);

  isl_ctx_set_max_operations(ctx, previousMaxOps);

  if (scheduleMap)
    isl_union_map_free(scheduleMap);
  if (writeMap)
    isl_union_map_free(writeMap);
  if (readMap)
    isl_union_map_free(readMap);

  if (isl_ctx_last_error(ctx) == isl_error_quota) {
    isl_ctx_reset_error(ctx);
    if (flowDep)
      isl_union_map_free(flowDep);
    appendScopLevelDiagnostic(
        outScop, PolyhedralFlowWawStatus::Timeout,
        "isl operation quota exceeded during strict WAW flow",
        scheduleSource);
    outScop.flowBasedWawStatus =
        stringifyFlowWawStatus(PolyhedralFlowWawStatus::Timeout);
    ++outScop.flowWawSummary.timeoutCount;
    return;
  }

  if (!flowDep) {
    PolyhedralFlowWawStatus status = PolyhedralFlowWawStatus::Unsupported;
    std::string reason =
        warning.empty() ? "strict WAW flow computation failed" : warning;
    appendScopLevelDiagnostic(outScop, status, reason, scheduleSource);
    outScop.flowBasedWawStatus = stringifyFlowWawStatus(status);
    ++outScop.flowWawSummary.unsupportedCount;
    return;
  }

  bool flowEmpty = isl_union_map_is_empty(flowDep);
  std::string flowText = islUnionMapToString(flowDep);
  PolyhedralFlowWawStatus scopStatus = flowEmpty
                                           ? PolyhedralFlowWawStatus::ProvenEmpty
                                           : PolyhedralFlowWawStatus::ProvenExists;

  appendScopLevelDiagnostic(outScop, scopStatus,
                            flowEmpty ? "strict WAW must flow dependence empty"
                                      : "strict WAW must flow dependence exists",
                            scheduleSource, flowText);
  outScop.flowWawDiagnostics.front().flowDependenceMap =
      OwnedIslUnionMap(flowDep);
  flowDep = nullptr;
  isl_union_map *flowDepLive = outScop.flowWawDiagnostics.front().flowDependenceMap.get();
  updateSummaryForStatus(outScop.flowWawSummary, scopStatus);
  outScop.flowBasedWawStatus = stringifyFlowWawStatus(scopStatus);

  bool structuralAnyExists = false;
  for (const PolyhedralWawDiagnostic &waw : scop.wawDiagnostics) {
    if (waw.status == PolyhedralWawStatus::Exists)
      structuralAnyExists = true;
  }
  std::string scopConsistency = classifyEvidenceConsistency(
      true, structuralAnyExists, !flowEmpty);
  outScop.flowWawDiagnostics.front().evidenceConsistency = scopConsistency;
  outScop.flowWawDiagnostics.front().relatedStructuralWawCount =
      scop.wawDiagnostics.size();
  if (llvm::StringRef(scopConsistency).starts_with("disagreement_"))
    ++outScop.flowWawSummary.disagreementCount;

  for (const PolyhedralWawDiagnostic &waw : scop.wawDiagnostics) {
    if (waw.status != PolyhedralWawStatus::Exists &&
        waw.status != PolyhedralWawStatus::Empty)
      continue;

    const PolyhedralAccess *srcAccess = nullptr;
    const PolyhedralAccess *dstAccess = nullptr;
    for (const PolyhedralAccess &access : scop.accessInstances) {
      if (access.accessInstanceId == waw.srcAccessInstanceId)
        srcAccess = &access;
      if (access.accessInstanceId == waw.dstAccessInstanceId)
        dstAccess = &access;
    }
    if (!srcAccess || !dstAccess)
      continue;

    isl_map *pairMap = waw.relationMap.isValid()
                           ? waw.relationMap.copy()
                           : nullptr;
    if (!pairMap) {
      isl_map *srcWrite = resolveAccessRelationMap(
          *srcAccess, ctx, &outScop.islEvidenceSummary, "flow_waw");
      isl_map *dstWrite = resolveAccessRelationMap(
          *dstAccess, ctx, &outScop.islEvidenceSummary, "flow_waw");
      pairMap = buildSameElementWriteRelation(srcWrite, dstWrite);
      if (srcWrite)
        isl_map_free(srcWrite);
      if (dstWrite)
        isl_map_free(dstWrite);
    }

    bool flowPairExists = unionMapIntersectsPair(flowDepLive, pairMap);
    bool structuralExists = waw.status == PolyhedralWawStatus::Exists;
    std::string consistency = classifyEvidenceConsistency(
        true, structuralExists, flowPairExists);

    PolyhedralFlowWawDiagnostic pairDiag;
    pairDiag.flowWawId = outScop.flowWawDiagnostics.size();
    pairDiag.status = scopStatus;
    pairDiag.reason = "cross-check with structural schedule-filtered WAW";
    pairDiag.scheduleSource = scheduleSource.str();
    pairDiag.relatedStructuralWawId = waw.wawId;
    pairDiag.relatedStructuralWawCount = 1;
    pairDiag.evidenceConsistency = consistency;
    outScop.flowWawDiagnostics.push_back(std::move(pairDiag));

    if (llvm::StringRef(consistency).starts_with("disagreement_")) {
      ++outScop.flowWawSummary.disagreementCount;
      for (PolyhedralWawDiagnostic &mutableWaw : outScop.wawDiagnostics) {
        if (mutableWaw.wawId != waw.wawId)
          continue;
        mutableWaw.proofStatus = "conflict_between_waw_evidence";
        break;
      }
    }
    if (pairMap)
      isl_map_free(pairMap);
  }

  if (flowDep)
    isl_union_map_free(flowDep);
#endif
}
