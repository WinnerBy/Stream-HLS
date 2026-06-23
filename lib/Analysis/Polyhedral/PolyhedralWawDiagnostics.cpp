#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccessFootprint.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralGuardDomain.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIslEvidence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScheduleTree.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/map.h"
#include "isl/union_map.h"
#endif

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyWawStatus(
    PolyhedralWawStatus status) {
  switch (status) {
  case PolyhedralWawStatus::Exists:
    return "exists";
  case PolyhedralWawStatus::Empty:
    return "empty";
  case PolyhedralWawStatus::Unknown:
    return "unknown";
  case PolyhedralWawStatus::SuppressedByDisjointFootprint:
    return "suppressed_by_disjoint_footprint";
  }
  return "unknown";
}

const char *mlir::streamhls::polyhedral::stringifyWawScheduleFilter(
    PolyhedralWawScheduleFilter filter) {
  switch (filter) {
  case PolyhedralWawScheduleFilter::None:
    return "none";
  case PolyhedralWawScheduleFilter::LexicalStmtOrder:
    return "lexical_stmt_order";
  case PolyhedralWawScheduleFilter::IslScheduleLexLt:
    return "isl_schedule_lex_lt";
  case PolyhedralWawScheduleFilter::SameStmtUnknown:
    return "same_stmt_unknown";
  case PolyhedralWawScheduleFilter::Unknown:
    return "unknown";
  }
  return "unknown";
}

namespace {

static bool isAvailableRelationText(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static unsigned footprintIdForAccess(const PolyhedralScop &scop,
                                   unsigned accessInstanceId) {
  for (const PolyhedralAccessFootprint &fp : scop.accessFootprints) {
    if (fp.accessInstanceId == accessInstanceId)
      return fp.footprintId;
  }
  return static_cast<unsigned>(-1);
}

static PolyhedralFootprintOverlapKind
footprintOverlapKind(const PolyhedralScop &scop, unsigned lhsFpId,
                     unsigned rhsFpId) {
  if (lhsFpId == static_cast<unsigned>(-1) ||
      rhsFpId == static_cast<unsigned>(-1))
    return PolyhedralFootprintOverlapKind::Unknown;
  for (const PolyhedralFootprintOverlap &overlap : scop.footprintOverlaps) {
    if ((overlap.lhsFootprintId == lhsFpId &&
         overlap.rhsFootprintId == rhsFpId) ||
        (overlap.lhsFootprintId == rhsFpId &&
         overlap.rhsFootprintId == lhsFpId))
      return overlap.kind;
  }
  return PolyhedralFootprintOverlapKind::Unknown;
}

static unsigned countEnclosingAffineIfOps(mlir::Operation *op,
                                          mlir::func::FuncOp func) {
  unsigned count = 0;
  for (mlir::Operation *parent = op->getParentOp(); parent && parent != func;
       parent = parent->getParentOp()) {
    if (isa<mlir::affine::AffineIfOp>(parent))
      ++count;
  }
  return count;
}

static void updateGuardValidationCounts(PolyhedralScop &scop) {
  scop.wawDiagnosticsSummary.nestedGuardConvertedCount = 0;
  scop.wawDiagnosticsSummary.symbolGuardConvertedCount = 0;
  for (const PolyhedralAccess &access : scop.accessInstances) {
    if (access.guardKind == GuardKind::None)
      continue;
    if (access.guardToDomainStatus != GuardToDomainStatus::Converted)
      continue;
    if (access.op && countEnclosingAffineIfOps(access.op, scop.func) >= 2)
      ++scop.wawDiagnosticsSummary.nestedGuardConvertedCount;
    if (!access.symbolNames.empty())
      ++scop.wawDiagnosticsSummary.symbolGuardConvertedCount;
  }
}

#if STREAMHLS_ENABLE_POLYHEDRAL

static std::string islMapToString(isl_map *map) {
  if (!map)
    return unavailableIslText("null map");
  char *cstr = isl_map_to_str(map);
  std::string result = cstr ? cstr : unavailableIslText("isl_map_to_str failed");
  free(cstr);
  return result;
}

static isl_map *readIslMap(isl_ctx *ctx, llvm::StringRef text) {
  if (!isAvailableRelationText(text))
    return nullptr;
  return isl_map_read_from_str(ctx, text.str().c_str());
}

static isl_map *resolveWriteMap(const PolyhedralAccess &access, isl_ctx *ctx,
                                PolyhedralIslEvidenceSummary *summary) {
  return resolveAccessRelationMap(access, ctx, summary, "waw");
}

static isl_map *buildSameElementWriteRelation(isl_map *srcWrite,
                                            isl_map *dstWrite) {
  if (!srcWrite || !dstWrite)
    return nullptr;
  isl_map *dstRev = isl_map_reverse(isl_map_copy(dstWrite));
  if (!dstRev)
    return nullptr;
  isl_map *sameElement = isl_map_apply_range(isl_map_copy(srcWrite), dstRev);
  return sameElement;
}

static bool mapIsEmpty(isl_map *map) {
  return !map || isl_map_is_empty(map);
}

static isl_union_map *unionMapsInto(isl_union_map *accum, isl_map *map) {
  if (!map)
    return accum;
  isl_union_map *single =
      isl_union_map_from_map(isl_map_copy(map));
  if (!accum)
    return single;
  isl_union_map *result = isl_union_map_union(accum, single);
  return result;
}

#endif

static void finalizeWawDependenceResult(
    PolyhedralScop &scop, PolyhedralDependenceResult &waw,
    DependenceCompleteness completeness, llvm::StringRef relationText,
    llvm::StringRef warning) {
  waw.kind = DependenceKind::WAW;
  waw.completeness = completeness;
  waw.status = stringifyDependenceCompleteness(completeness);
  waw.relationText = relationText.str();
  waw.islRelationText = relationText.str();
  if (!warning.empty())
    waw.warnings.push_back(warning.str());
  scop.dependences.waw = std::move(waw);
}

} // namespace

void mlir::streamhls::polyhedral::buildScheduleFilteredWawDiagnostics(
    PolyhedralScop &scop, IslCtxOwner &ctxOwner,
    llvm::SmallVectorImpl<PolyhedralDependenceFact> *outFacts) {
  scop.wawDiagnostics.clear();
  scop.wawDiagnosticsSummary = PolyhedralWawDiagnosticsSummary{};
  updateGuardValidationCounts(scop);

  PolyhedralDependenceResult wawResult;
  wawResult.kind = DependenceKind::WAW;
  wawResult.inputWriteEntries = scop.islUnionWriteEntries;
  wawResult.inputScheduleEntries = scop.islUnionScheduleEntries;

#if !STREAMHLS_ENABLE_POLYHEDRAL
  finalizeWawDependenceResult(
      scop, wawResult, DependenceCompleteness::Unavailable,
      unavailableIslText("STREAMHLS_ENABLE_POLYHEDRAL=OFF"), "");
  return;
#else
  isl_ctx *ctx = ctxOwner.get();
  if (!ctx) {
    finalizeWawDependenceResult(
        scop, wawResult, DependenceCompleteness::Unavailable,
        unavailableIslText("isl_ctx unavailable"), "");
    return;
  }

  llvm::StringRef scheduleSource;
  isl_union_map *scheduleUnion = resolveDependenceScheduleMap(
      scop, ctxOwner, scheduleSource, &scop.islEvidenceSummary);
  isl_union_map *scheduleOrderUnion = nullptr;
  const bool scheduleTreeTrusted = isScheduleTreeSemanticsFaithful(scop);
  const bool scheduleTreeActive = scheduleSource == "isl_schedule_tree";
  if (scheduleUnion) {
    if (scheduleTreeTrusted)
      ++scop.wawDiagnosticsSummary.originalScheduleAvailableCount;
    if (scheduleTreeTrusted)
      scheduleOrderUnion = buildScheduleLexLtUnionOrder(ctx, scheduleUnion);
  } else {
    scheduleSource = "legacy_flat_map_fallback";
  }

  if (scheduleTreeTrusted)
    ++scop.wawDiagnosticsSummary.wawScheduleSourceIslScheduleCount;
  else if (scheduleSource == "legacy_flat_map_fallback")
    ++scop.wawDiagnosticsSummary.wawScheduleSourceLegacyCount;

  llvm::SmallVector<unsigned, 8> writeInstanceIds;
  for (const PolyhedralAccess &access : scop.accessInstances) {
    if (access.kind != AccessKind::MustWrite)
      continue;
    if (!isAvailableRelationText(access.islRelationText))
      continue;
    writeInstanceIds.push_back(access.accessInstanceId);
  }

  if (writeInstanceIds.size() < 2) {
    if (scheduleUnion)
      isl_union_map_free(scheduleUnion);
    if (scheduleOrderUnion)
      isl_union_map_free(scheduleOrderUnion);
    finalizeWawDependenceResult(
        scop, wawResult, DependenceCompleteness::Complete, "{ }", "");
    return;
  }

  unsigned nextFactId =
      outFacts ? outFacts->size() : scop.dependenceFacts.size();
  isl_union_map *wawUnion = nullptr;
  unsigned wawId = 0;

  for (unsigned i = 0; i < writeInstanceIds.size(); ++i) {
    for (unsigned j = 0; j < writeInstanceIds.size(); ++j) {
      if (i == j)
        continue;

      const unsigned srcId = writeInstanceIds[i];
      const unsigned dstId = writeInstanceIds[j];
      const PolyhedralAccess &srcAccess = scop.accessInstances[srcId];
      const PolyhedralAccess &dstAccess = scop.accessInstances[dstId];

      PolyhedralWawDiagnostic diag;
      diag.wawId = wawId++;
      diag.srcAccessInstanceId = srcId;
      diag.dstAccessInstanceId = dstId;
      diag.srcStmtId = srcAccess.stmtId;
      diag.dstStmtId = dstAccess.stmtId;
      diag.memrefId = static_cast<int>(srcAccess.memrefId);
      diag.scheduleSource = scheduleSource.str();

      if (srcAccess.memrefId != dstAccess.memrefId) {
        diag.status = PolyhedralWawStatus::Empty;
        diag.scheduleFilter = PolyhedralWawScheduleFilter::None;
        diag.reason = "different memref; no WAW";
        ++scop.wawDiagnosticsSummary.wawRelationEmptyCount;
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      unsigned srcFp = footprintIdForAccess(scop, srcId);
      unsigned dstFp = footprintIdForAccess(scop, dstId);
      PolyhedralFootprintOverlapKind overlap =
          footprintOverlapKind(scop, srcFp, dstFp);

      if (overlap == PolyhedralFootprintOverlapKind::Disjoint) {
        diag.status = PolyhedralWawStatus::SuppressedByDisjointFootprint;
        diag.scheduleFilter = PolyhedralWawScheduleFilter::None;
        diag.reason =
            "write footprints disjoint; schedule-filtered WAW suppressed";
        ++scop.wawDiagnosticsSummary.wawSuppressedByDisjointFootprintCount;
        ++scop.wawDiagnosticsSummary.wawRelationEmptyCount;
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      if (overlap == PolyhedralFootprintOverlapKind::Unknown) {
        diag.status = PolyhedralWawStatus::Unknown;
        diag.scheduleFilter = PolyhedralWawScheduleFilter::Unknown;
        diag.reason =
            "write footprint overlap unknown; conservative WAW unavailable";
        ++scop.wawDiagnosticsSummary.wawRelationUnknownCount;
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      if (srcAccess.stmtId >= scop.statements.size() ||
          dstAccess.stmtId >= scop.statements.size()) {
        diag.status = PolyhedralWawStatus::Unknown;
        diag.reason = "missing statement metadata";
        ++scop.wawDiagnosticsSummary.wawRelationUnknownCount;
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      const PolyhedralStmt &srcStmt = scop.statements[srcAccess.stmtId];
      const PolyhedralStmt &dstStmt = scop.statements[dstAccess.stmtId];

      isl_map *srcMap = resolveWriteMap(srcAccess, ctx, &scop.islEvidenceSummary);
      isl_map *dstMap = resolveWriteMap(dstAccess, ctx, &scop.islEvidenceSummary);
      if (!srcMap || !dstMap) {
        if (srcMap)
          isl_map_free(srcMap);
        if (dstMap)
          isl_map_free(dstMap);
        diag.status = PolyhedralWawStatus::Unknown;
        diag.proofStatus = "unknown";
        diag.missingEvidence = "write_access_isl_maps";
        diag.proofObligation = "parse write access ISL maps";
        diag.reason = "failed to parse write access ISL maps";
        ++scop.wawDiagnosticsSummary.wawRelationUnknownCount;
        ++scop.wawDiagnosticsSummary.wawScheduleOrderUnknownCount;
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      isl_map *sameElement = buildSameElementWriteRelation(srcMap, dstMap);
      isl_map_free(srcMap);
      isl_map_free(dstMap);

      if (!sameElement) {
        diag.status = PolyhedralWawStatus::Unknown;
        diag.proofStatus = "unknown";
        diag.missingEvidence = "same_element_relation";
        diag.proofObligation = "compose write-write same-element relation";
        diag.reason = "ISL same-element write-write composition failed";
        ++scop.wawDiagnosticsSummary.wawRelationUnknownCount;
        ++scop.wawDiagnosticsSummary.wawScheduleOrderUnknownCount;
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      if (scheduleOrderUnion) {
        diag.scheduleFilter = PolyhedralWawScheduleFilter::IslScheduleLexLt;
        ++scop.wawDiagnosticsSummary.wawScheduleFilteredCount;

        isl_union_map *sameUnion =
            isl_union_map_from_map(isl_map_copy(sameElement));
        isl_union_map *ordered = isl_union_map_intersect(
            sameUnion, isl_union_map_copy(scheduleOrderUnion));
        if (!ordered) {
          diag.status = PolyhedralWawStatus::Unknown;
          diag.proofStatus = "unknown";
          diag.missingEvidence = "schedule_order_intersection";
          diag.proofObligation =
              "intersect same_element with schedule lex_lt order";
          diag.reason =
              "schedule-backed WAW intersection failed; schedule_source=" +
              scheduleSource.str();
          ++scop.wawDiagnosticsSummary.wawRelationUnknownCount;
          ++scop.wawDiagnosticsSummary.wawScheduleOrderUnknownCount;
          isl_map_free(sameElement);
          scop.wawDiagnostics.push_back(std::move(diag));
          continue;
        }

        if (isl_union_map_is_empty(ordered)) {
          diag.status = PolyhedralWawStatus::Empty;
          diag.proofStatus = "empty";
          diag.reason =
              "schedule-backed WAW empty after same_element ∩ schedule lex_lt; "
              "schedule_source=" +
              scheduleSource.str() + "; schedule_filter=isl_schedule_lex_lt";
          ++scop.wawDiagnosticsSummary.wawRelationEmptyCount;
          ++scop.wawDiagnosticsSummary.wawScheduleOrderEmptyCount;
          if (srcAccess.stmtId == dstAccess.stmtId) {
            ++scop.wawDiagnosticsSummary.wawSameStatementResolvedCount;
            ++scop.wawDiagnosticsSummary.wawResolvedByOriginalScheduleCount;
            diag.reason += "; waw_resolved_by_original_schedule";
          }
          isl_map_free(sameElement);
          isl_union_map_free(ordered);
          scop.wawDiagnostics.push_back(std::move(diag));
          continue;
        }

        char *orderedCstr = isl_union_map_to_str(ordered);
        diag.status = PolyhedralWawStatus::Exists;
        diag.proofStatus = "exists";
        diag.relationText = orderedCstr ? orderedCstr : "";
        if (orderedCstr)
          free(orderedCstr);
        diag.reason =
            "schedule-filtered WAW via same_element ∩ schedule lex_lt; "
            "schedule_source=" +
            scheduleSource.str() + "; schedule_filter=isl_schedule_lex_lt";
        ++scop.wawDiagnosticsSummary.wawRelationExistsCount;
        isl_map *orderedMap = isl_map_from_union_map(isl_union_map_copy(ordered));
        if (orderedMap) {
          diag.relationMap = OwnedIslMap(isl_map_copy(orderedMap));
          wawUnion = unionMapsInto(wawUnion, isl_map_copy(orderedMap));
        }

        if (outFacts && orderedMap) {
          PolyhedralDependenceFact fact;
          fact.factId = nextFactId++;
          fact.kind = DependenceKind::WAW;
          fact.srcStmtId = srcAccess.stmtId;
          fact.dstStmtId = dstAccess.stmtId;
          fact.completeness = DependenceCompleteness::Partial;
          fact.relationText = diag.relationText;
          fact.provenance = "schedule_filtered_waw:isl_schedule_lex_lt";
          fact.reason = diag.reason;
          fact.mapStatus = PolyhedralDependenceFactMapStatus::Available;
          fact.relationMap = OwnedIslMap(isl_map_copy(orderedMap));
          outFacts->push_back(std::move(fact));
        }

        if (orderedMap)
          isl_map_free(orderedMap);
        isl_map_free(sameElement);
        isl_union_map_free(ordered);
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      if (srcAccess.stmtId == dstAccess.stmtId) {
        diag.status = PolyhedralWawStatus::Unknown;
        diag.scheduleFilter = PolyhedralWawScheduleFilter::SameStmtUnknown;
        diag.proofStatus = "unknown";
        diag.missingEvidence = "original_schedule_tree";
        diag.proofObligation = "construct isl_schedule tree for loop-carried order";
        diag.reason =
            "same statement write pair; loop-carried WAW order not proven";
        ++scop.wawDiagnosticsSummary.wawRelationUnknownCount;
        isl_map_free(sameElement);
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      if (srcStmt.lexicalOrder >= dstStmt.lexicalOrder) {
        diag.status = PolyhedralWawStatus::Empty;
        diag.scheduleFilter = PolyhedralWawScheduleFilter::LexicalStmtOrder;
        diag.proofStatus = "empty";
        diag.reason =
            "reverse lexical statement order; no forward WAW in this direction; "
            "schedule_source=legacy_flat_map_fallback";
        ++scop.wawDiagnosticsSummary.wawRelationEmptyCount;
        ++scop.wawDiagnosticsSummary.wawScheduleOrderEmptyCount;
        isl_map_free(sameElement);
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      diag.scheduleFilter = PolyhedralWawScheduleFilter::LexicalStmtOrder;
      ++scop.wawDiagnosticsSummary.wawScheduleFilteredCount;

      if (mapIsEmpty(sameElement)) {
        diag.status = PolyhedralWawStatus::Empty;
        diag.proofStatus = "empty";
        diag.reason =
            "same-element write-write relation empty after footprint overlap; "
            "schedule_source=legacy_flat_map_fallback";
        ++scop.wawDiagnosticsSummary.wawRelationEmptyCount;
        isl_map_free(sameElement);
        scop.wawDiagnostics.push_back(std::move(diag));
        continue;
      }

      diag.status = PolyhedralWawStatus::Exists;
      diag.proofStatus = "exists";
      diag.relationText = islMapToString(sameElement);
      diag.reason =
          "schedule-filtered WAW via ISL apply_range(write, reverse(write)) "
          "with lexical_stmt_order; schedule_source=legacy_flat_map_fallback";
      ++scop.wawDiagnosticsSummary.wawRelationExistsCount;

      diag.relationMap = OwnedIslMap(isl_map_copy(sameElement));
      wawUnion = unionMapsInto(wawUnion, sameElement);

      if (outFacts) {
        PolyhedralDependenceFact fact;
        fact.factId = nextFactId++;
        fact.kind = DependenceKind::WAW;
        fact.srcStmtId = srcAccess.stmtId;
        fact.dstStmtId = dstAccess.stmtId;
        fact.completeness = DependenceCompleteness::Partial;
        fact.relationText = diag.relationText;
        fact.provenance = "schedule_filtered_waw:same_element_write_intersection";
        fact.reason = diag.reason;
        fact.mapStatus = PolyhedralDependenceFactMapStatus::Available;
        fact.relationMap = OwnedIslMap(isl_map_copy(sameElement));
        outFacts->push_back(std::move(fact));
      }

      isl_map_free(sameElement);
      scop.wawDiagnostics.push_back(std::move(diag));
    }
  }

  if (scheduleUnion)
    isl_union_map_free(scheduleUnion);
  if (scheduleOrderUnion)
    isl_union_map_free(scheduleOrderUnion);

  std::string unionText = "{ }";
  DependenceCompleteness completeness = DependenceCompleteness::Partial;
  if (wawUnion) {
    char *cstr = isl_union_map_to_str(wawUnion);
    unionText = cstr ? cstr : unavailableIslText("isl_union_map_to_str failed");
    free(cstr);
    if (scop.wawDiagnosticsSummary.wawRelationUnknownCount == 0 &&
        scop.coverage.skippedInstances == 0 &&
        scop.coverage.convertedWriteInstances == scop.coverage.writeInstanceCount)
      completeness = DependenceCompleteness::Complete;
    isl_union_map_free(wawUnion);
  } else if (scop.wawDiagnosticsSummary.wawRelationExistsCount == 0 &&
             scop.wawDiagnosticsSummary.wawRelationUnknownCount == 0) {
    completeness = DependenceCompleteness::Complete;
  }

  std::string warning;
  if (scop.wawDiagnosticsSummary.wawRelationUnknownCount > 0)
    warning = "some write-write pairs remain unknown conservative";

  finalizeWawDependenceResult(scop, wawResult, completeness, unionText, warning);
#endif
}

bool mlir::streamhls::polyhedral::memrefHasScheduleFilteredWawHazard(
    const PolyhedralScop &scop, unsigned memrefId) {
  bool sawWriter = false;
  bool sawExists = false;
  bool sawUnknown = false;

  for (const PolyhedralWawDiagnostic &diag : scop.wawDiagnostics) {
    if (static_cast<unsigned>(diag.memrefId) != memrefId)
      continue;
    if (diag.status == PolyhedralWawStatus::Exists)
      sawExists = true;
    else if (diag.status == PolyhedralWawStatus::Unknown)
      sawUnknown = true;
  }

  for (const PolyhedralAccess &access : scop.accessInstances) {
    if (access.memrefId == memrefId && access.kind == AccessKind::MustWrite)
      sawWriter = true;
  }

  if (!sawWriter)
    return false;
  if (sawExists)
    return true;
  if (sawUnknown)
    return true;

  if (!scop.wawDiagnostics.empty())
    return false;

  for (const PolyhedralMemrefWawHazardRefinement &refinement :
       scop.footprintDiagnostics.wawRefinements) {
    if (refinement.memrefId != memrefId)
      continue;
    if (refinement.status ==
        PolyhedralMemrefWawHazardStatus::SuppressedByDisjointFootprints)
      return false;
    return true;
  }
  return false;
}
