#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceFact.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIslEvidence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScheduleTree.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"

#include "llvm/ADT/StringRef.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/flow.h"
#include "isl/union_map.h"
#endif

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyDependenceKind(
    DependenceKind kind) {
  switch (kind) {
  case DependenceKind::RAW:
    return "RAW";
  case DependenceKind::WAR:
    return "WAR";
  case DependenceKind::WAW:
    return "WAW";
  case DependenceKind::MayRAW:
    return "MayRAW";
  case DependenceKind::MayWAR:
    return "MayWAR";
  case DependenceKind::MayWAW:
    return "MayWAW";
  case DependenceKind::Unknown:
    return "Unknown";
  }
  return "Unknown";
}

const char *mlir::streamhls::polyhedral::stringifyDependenceCompleteness(
    DependenceCompleteness completeness) {
  switch (completeness) {
  case DependenceCompleteness::Complete:
    return "complete";
  case DependenceCompleteness::Partial:
    return "partial";
  case DependenceCompleteness::Skipped:
    return "skipped";
  case DependenceCompleteness::Unavailable:
    return "unavailable";
  }
  return "unavailable";
}

namespace {

static bool unionTextValid(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static void copyCoverageHistogram(
    const PolyhedralCoverage &coverage,
    llvm::SmallVectorImpl<std::pair<std::string, unsigned>> &dst) {
  dst.clear();
  for (const auto &entry : coverage.unsupportedReasonHistogram)
    dst.emplace_back(entry.first, entry.second);
}

static void copyCoverageHistogramToMap(
    const PolyhedralCoverage &coverage, llvm::StringMap<unsigned> &dst) {
  dst.clear();
  for (const auto &entry : coverage.unsupportedReasonHistogram)
    dst[entry.first] = entry.second;
}

static PolyhedralDependenceCoverage
buildDependenceCoverage(const PolyhedralScop &scop) {
  PolyhedralDependenceCoverage depCov;
  const PolyhedralCoverage &cov = scop.coverage;
  depCov.readInstances = cov.readInstanceCount;
  depCov.convertedReadInstances = cov.convertedReadInstances;
  depCov.writeInstances = cov.writeInstanceCount;
  depCov.convertedWriteInstances = cov.convertedWriteInstances;
  depCov.skippedInstances = cov.skippedInstances;
  copyCoverageHistogram(cov, depCov.unsupportedReasons);

  bool readOk = unionTextValid(scop.islReadUnionMapText) &&
                scop.islUnionReadEntries > 0;
  bool writeOk = unionTextValid(scop.islWriteUnionMapText) &&
                 scop.islUnionWriteEntries > 0;
  bool scheduleOk =
      (isScheduleTreeSemanticsFaithful(scop) &&
       unionTextValid(scop.derivedScheduleMapText)) ||
      (unionTextValid(scop.islScheduleUnionMapText) &&
       scop.islUnionScheduleEntries > 0);

  if (!writeOk || !scheduleOk) {
    depCov.completeness = DependenceCompleteness::Unavailable;
    depCov.reason = "missing valid write/schedule union maps";
    return depCov;
  }

  if (!readOk) {
    depCov.completeness = DependenceCompleteness::Partial;
    depCov.reason = "no read union map (write-only scop or unreadable reads)";
    return depCov;
  }

  if (cov.skippedInstances == 0 && scop.islUnionSkipped == 0 &&
      cov.convertedReadInstances == cov.readInstanceCount &&
      cov.convertedWriteInstances == cov.writeInstanceCount) {
    depCov.completeness = DependenceCompleteness::Complete;
    depCov.reason = "all access instances converted; union maps valid";
    return depCov;
  }

  depCov.completeness = DependenceCompleteness::Partial;
  depCov.reason = "some access instances or union entries were skipped";
  return depCov;
}

static bool mapsAvailableForKind(const PolyhedralScop &scop, DependenceKind kind) {
  bool scheduleOk =
      (isScheduleTreeSemanticsFaithful(scop) &&
       unionTextValid(scop.derivedScheduleMapText)) ||
      (unionTextValid(scop.islScheduleUnionMapText) &&
       scop.islUnionScheduleEntries > 0);
  if (!unionTextValid(scop.islWriteUnionMapText) || !scheduleOk)
    return false;
  if (scop.islUnionWriteEntries == 0)
    return false;
  if (kind == DependenceKind::WAW)
    return true;
  return unionTextValid(scop.islReadUnionMapText) && scop.islUnionReadEntries > 0;
}

static DependenceCompleteness
kindCompleteness(const PolyhedralScop &scop, DependenceKind kind,
                 const PolyhedralCoverage &cov) {
  if (!mapsAvailableForKind(scop, kind))
    return DependenceCompleteness::Unavailable;

  bool instancesComplete = cov.skippedInstances == 0 && scop.islUnionSkipped == 0;
  if (kind == DependenceKind::WAW) {
    if (instancesComplete &&
        cov.convertedWriteInstances == cov.writeInstanceCount)
      return DependenceCompleteness::Complete;
    return DependenceCompleteness::Partial;
  }

  if (instancesComplete && cov.convertedReadInstances == cov.readInstanceCount &&
      cov.convertedWriteInstances == cov.writeInstanceCount)
    return DependenceCompleteness::Complete;
  return DependenceCompleteness::Partial;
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
  if (!unionTextValid(text))
    return nullptr;
  return isl_union_map_read_from_str(ctx, text.str().c_str());
}

static isl_union_map *resolveInputUnionMap(const OwnedIslUnionMap &live,
                                           isl_ctx *ctx, llvm::StringRef text,
                                           PolyhedralIslEvidenceSummary *summary,
                                           llvm::StringRef consumer) {
  if (live.isValid())
    return live.copy();
  if (summary)
    recordTextReparseFallback(
        *summary, "dependence",
        (consumer + " union map text reparse").str());
  return readUnionMap(ctx, text);
}

static bool computeUnionFlow(isl_union_map *sink, isl_union_map *mustSource,
                             isl_union_map *schedule, bool useMustDep,
                             std::string &outDep, isl_union_map **outDepUnion,
                             std::string &warning) {
  if (outDepUnion)
    *outDepUnion = nullptr;
  if (!sink || !mustSource) {
    warning = "failed to parse sink or source union map";
    return false;
  }

  isl_union_access_info *accessInfo =
      isl_union_access_info_from_sink(isl_union_map_copy(sink));
  accessInfo = isl_union_access_info_set_must_source(
      accessInfo, isl_union_map_copy(mustSource));
  if (schedule)
    accessInfo = isl_union_access_info_set_schedule_map(
        accessInfo, isl_union_map_copy(schedule));

  isl_union_flow *flow = isl_union_access_info_compute_flow(accessInfo);
  if (!flow) {
    warning = "isl_union_access_info_compute_flow failed";
    return false;
  }

  isl_union_map *dep = useMustDep ? isl_union_flow_get_must_dependence(flow)
                                  : isl_union_flow_get_may_dependence(flow);
  isl_union_flow_free(flow);
  if (!dep) {
    warning = "isl_union_flow_get_dependence failed";
    return false;
  }

  bool empty = isl_union_map_is_empty(dep);
  outDep = islUnionMapToString(dep);
  if (outDepUnion) {
    *outDepUnion = dep;
    dep = nullptr;
  }
  if (dep)
    isl_union_map_free(dep);
  if (empty)
    warning = "dependence relation is empty";
  return true;
}
#endif

static void finalizeDependenceResult(
    PolyhedralDependenceResult &result, DependenceKind kind,
    DependenceCompleteness kindCov, const PolyhedralScop &scop, bool computed,
    bool experimental, const std::string &computeWarning,
    const std::string &overallReason) {
  result.kind = kind;
  result.inputReadEntries = scop.islUnionReadEntries;
  result.inputWriteEntries = scop.islUnionWriteEntries;
  result.inputScheduleEntries = scop.islUnionScheduleEntries;
  result.skippedReadEntries =
      scop.coverage.readInstanceCount - scop.coverage.convertedReadInstances;
  result.skippedWriteEntries =
      scop.coverage.writeInstanceCount - scop.coverage.convertedWriteInstances;
  copyCoverageHistogramToMap(scop.coverage, result.unsupportedReasonHistogram);

  if (kindCov == DependenceCompleteness::Unavailable) {
    result.completeness = DependenceCompleteness::Unavailable;
    result.status = "unavailable";
    std::string reason = computeWarning.empty()
                             ? "missing union maps required for dependence kind"
                             : computeWarning;
    result.relationText = unavailableIslText(reason);
    result.islRelationText = result.relationText;
    result.warnings.push_back(reason);
    return;
  }

  if (!computed) {
    result.completeness = experimental ? DependenceCompleteness::Skipped
                                       : DependenceCompleteness::Unavailable;
    result.status = experimental ? "experimental-unavailable" : "unavailable";
    result.relationText = unavailableIslText(
        computeWarning.empty() ? "flow computation failed" : computeWarning);
    result.islRelationText = result.relationText;
    if (!computeWarning.empty())
      result.warnings.push_back(computeWarning);
    if (!overallReason.empty() && kindCov == DependenceCompleteness::Partial)
      result.warnings.push_back(overallReason);
    return;
  }

  result.completeness = kindCov;
  if (experimental && kindCov == DependenceCompleteness::Complete)
    result.completeness = DependenceCompleteness::Partial;

  result.status = stringifyDependenceCompleteness(result.completeness);
  if (experimental)
    result.warnings.push_back(
        "experimental anti/output dependence via ISL flow");
  if (!computeWarning.empty())
    result.warnings.push_back(computeWarning);
  if (kindCov == DependenceCompleteness::Partial && !overallReason.empty())
    result.warnings.push_back(overallReason);
}

static PolyhedralDependenceResult
computeKindDependence(const PolyhedralScop &scop,
                      const PolyhedralDependenceCoverage &depCov,
                      IslCtxOwner &ctxOwner, DependenceKind kind,
                      bool experimental,
                      llvm::SmallVectorImpl<PolyhedralDependenceFact> *outFacts,
                      unsigned &nextFactId,
                      PolyhedralIslEvidenceSummary *evidenceSummary) {
  PolyhedralDependenceResult result;
  DependenceCompleteness kindCov =
      kindCompleteness(scop, kind, scop.coverage);
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (!mapsAvailableForKind(scop, kind)) {
    std::string reason = "missing union maps required for dependence kind";
    finalizeDependenceResult(result, kind, DependenceCompleteness::Unavailable,
                             scop, false, experimental, reason, depCov.reason);
    return result;
  }

  isl_ctx *ctx = ctxOwner.get();
  isl_union_map *readMap = resolveInputUnionMap(
      scop.islReadUnionMap, ctx, scop.islReadUnionMapText, evidenceSummary,
      "read");
  isl_union_map *writeMap = resolveInputUnionMap(
      scop.islWriteUnionMap, ctx, scop.islWriteUnionMapText, evidenceSummary,
      "write");
  llvm::StringRef scheduleSource;
  isl_union_map *scheduleMap = resolveDependenceScheduleMap(
      scop, ctxOwner, scheduleSource, evidenceSummary);

  isl_union_map *sink = nullptr;
  isl_union_map *source = nullptr;
  isl_union_map *sourceOwned = nullptr;

  switch (kind) {
  case DependenceKind::RAW:
    sink = readMap;
    source = writeMap;
    break;
  case DependenceKind::WAR:
    sink = writeMap;
    source = readMap;
    break;
  case DependenceKind::WAW:
    // ISL flow with identical write source/sink can hang; defer to future work.
    if (readMap)
      isl_union_map_free(readMap);
    if (writeMap)
      isl_union_map_free(writeMap);
    if (scheduleMap)
      isl_union_map_free(scheduleMap);
    finalizeDependenceResult(
        result, kind, kindCov, scop, false, experimental,
        "WAW via write-as-source-and-sink ISL flow deferred (use schedule+intersection in future)",
        depCov.reason);
    return result;
  default:
    if (readMap)
      isl_union_map_free(readMap);
    if (writeMap)
      isl_union_map_free(writeMap);
    if (scheduleMap)
      isl_union_map_free(scheduleMap);
    finalizeDependenceResult(result, kind, kindCov, scop, false, experimental,
                             "unsupported dependence kind", depCov.reason);
    return result;
  }

  std::string depText;
  std::string warning;
  isl_union_map *depUnion = nullptr;
  bool ok = computeUnionFlow(sink, source, scheduleMap, /*useMustDep=*/true,
                             depText, &depUnion, warning);

  if (readMap)
    isl_union_map_free(readMap);
  if (writeMap)
    isl_union_map_free(writeMap);
  if (sourceOwned)
    isl_union_map_free(sourceOwned);
  if (scheduleMap)
    isl_union_map_free(scheduleMap);

  if (ok) {
    result.islRelationText = depText;
    result.relationText = depText;
    if (outFacts && depUnion) {
      buildDependenceFactsFromUnionMap(
          depUnion, kind, kindCov,
          experimental ? "isl_union_access_info_compute_flow:experimental"
                         : "isl_union_access_info_compute_flow:must",
          *outFacts, nextFactId);
    }
  }
  if (depUnion)
    isl_union_map_free(depUnion);
  finalizeDependenceResult(result, kind, kindCov, scop, ok, experimental,
                           warning, depCov.reason);
#else
  finalizeDependenceResult(result, kind, kindCov, scop, false, experimental,
                           "STREAMHLS_ENABLE_POLYHEDRAL=OFF", depCov.reason);
#endif
  return result;
}

} // namespace

mlir::streamhls::polyhedral::PolyhedralDependenceDiagnostics
mlir::streamhls::polyhedral::computeDependenceDiagnostics(
    PolyhedralScop &scop, IslCtxOwner &ctxOwner,
    llvm::SmallVectorImpl<PolyhedralDependenceFact> *outFacts) {
  PolyhedralDependenceDiagnostics diagnostics;
  diagnostics.enabled = true;
  diagnostics.coverage = buildDependenceCoverage(scop);

  unsigned nextFactId = 0;
  diagnostics.raw = computeKindDependence(
      scop, diagnostics.coverage, ctxOwner, DependenceKind::RAW,
      /*experimental=*/false, outFacts, nextFactId, &scop.islEvidenceSummary);
  diagnostics.war = computeKindDependence(
      scop, diagnostics.coverage, ctxOwner, DependenceKind::WAR,
      /*experimental=*/true, outFacts, nextFactId, &scop.islEvidenceSummary);

  return diagnostics;
}
