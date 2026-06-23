#include "streamhls/Analysis/Polyhedral/PolyhedralProducerConsumerProof.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceDistance.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceFact.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScheduleTree.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"

#include "llvm/ADT/STLExtras.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/map.h"
#include "isl/union_map.h"
#endif

using namespace mlir::streamhls::polyhedral;

namespace {

static void appendUnique(llvm::SmallVectorImpl<unsigned> &values,
                         unsigned value) {
  if (!llvm::is_contained(values, value))
    values.push_back(value);
}

static std::string memrefLabel(const PolyhedralScop &scop, int memrefId) {
  if (memrefId < 0)
    return "unknown";
  return "M" + std::to_string(memrefId);
}

static void collectAccessIdsForStmt(const PolyhedralScop &scop, unsigned stmtId,
                                    AccessKind kind,
                                    llvm::SmallVectorImpl<unsigned> &out) {
  for (const PolyhedralAccess &access : scop.accessInstances) {
    if (access.stmtId != stmtId || access.kind != kind)
      continue;
    appendUnique(out, access.accessInstanceId);
  }
}

static int inferMemrefForRawPair(const PolyhedralScop &scop,
                                 unsigned producerStmtId,
                                 unsigned consumerStmtId) {
  llvm::SmallVector<unsigned, 4> writeMemrefs;
  llvm::SmallVector<unsigned, 4> readMemrefs;
  for (const PolyhedralAccess &access : scop.accessInstances) {
    if (access.stmtId == producerStmtId && access.kind == AccessKind::MustWrite)
      appendUnique(writeMemrefs, access.memrefId);
    if (access.stmtId == consumerStmtId && access.kind == AccessKind::Read)
      appendUnique(readMemrefs, access.memrefId);
  }
  for (unsigned memrefId : writeMemrefs) {
    if (llvm::is_contained(readMemrefs, memrefId))
      return static_cast<int>(memrefId);
  }
  if (!writeMemrefs.empty())
    return static_cast<int>(writeMemrefs.front());
  if (!readMemrefs.empty())
    return static_cast<int>(readMemrefs.front());
  return -1;
}

static bool accessHasGuard(const PolyhedralScop &scop, unsigned accessId) {
  if (accessId >= scop.accessInstances.size())
    return false;
  return scop.accessInstances[accessId].guardKind != GuardKind::None;
}

#if STREAMHLS_ENABLE_POLYHEDRAL

struct FirstMapCollector {
  isl_map *map = nullptr;
};

static isl_stat takeFirstMap(__isl_take isl_map *map, void *user) {
  auto *collector = static_cast<FirstMapCollector *>(user);
  if (collector->map) {
    isl_map_free(map);
    return isl_stat_ok;
  }
  collector->map = map;
  return isl_stat_ok;
}

static OwnedIslMap extractRepresentativeMap(isl_union_map *unionMap) {
  if (!unionMap || isl_union_map_is_empty(unionMap))
    return OwnedIslMap();
  FirstMapCollector collector;
  isl_union_map_foreach_map(unionMap, takeFirstMap, &collector);
  if (!collector.map)
    return OwnedIslMap();
  return OwnedIslMap(collector.map);
}

struct OrderedDependenceResult {
  std::string scheduleOrderStatus;
  OwnedIslMap orderedMap;
  bool scheduleOrderAvailable = false;
  bool orderedAvailable = false;
};

static OrderedDependenceResult
computeOrderedDependence(const PolyhedralScop &scop,
                         const PolyhedralDependenceFact &fact,
                         IslCtxOwner &ctxOwner) {
  OrderedDependenceResult result;
  if (!fact.relationMap.isValid()) {
    result.scheduleOrderStatus = "missing_dependence_relation";
    return result;
  }
  if (!isScheduleTreeSemanticsFaithful(scop)) {
    result.scheduleOrderStatus = "untrusted_global_schedule";
    return result;
  }

  isl_ctx *ctx = ctxOwner.get();
  if (!ctx) {
    result.scheduleOrderStatus = "error";
    return result;
  }

  llvm::StringRef scheduleSource;
  isl_union_map *scheduleUnion = resolveDependenceScheduleMap(
      scop, ctxOwner, scheduleSource, nullptr);
  if (!scheduleUnion && scop.derivedScheduleMap.isValid())
    scheduleUnion = scop.derivedScheduleMap.copy();

  isl_union_map *scheduleOrderUnion = nullptr;
  if (scheduleUnion)
    scheduleOrderUnion = buildScheduleLexLtUnionOrder(ctx, scheduleUnion);

  if (!scheduleOrderUnion) {
    if (scheduleUnion)
      isl_union_map_free(scheduleUnion);
    result.scheduleOrderStatus = "trusted_order_unavailable";
    return result;
  }

  result.scheduleOrderAvailable = true;
  isl_union_map *depUnion =
      isl_union_map_from_map(fact.relationMap.copy());
  isl_union_map *ordered = isl_union_map_intersect(
      depUnion, isl_union_map_copy(scheduleOrderUnion));

  if (scheduleUnion)
    isl_union_map_free(scheduleUnion);
  isl_union_map_free(scheduleOrderUnion);

  if (!ordered) {
    result.scheduleOrderStatus = "error";
    return result;
  }

  if (isl_union_map_is_empty(ordered)) {
    result.scheduleOrderStatus = "ordered_relation_empty";
    isl_union_map_free(ordered);
    return result;
  }

  result.scheduleOrderStatus = "ordered_relation_nonempty";
  result.orderedMap = extractRepresentativeMap(ordered);
  result.orderedAvailable = result.orderedMap.isValid();
  isl_union_map_free(ordered);
  return result;
}

#endif

static std::string classifyGuardAlignment(const PolyhedralScop &scop,
                                          llvm::ArrayRef<unsigned> producerIds,
                                          llvm::ArrayRef<unsigned> consumerIds) {
  bool anyGuard = false;
  for (unsigned id : producerIds) {
    if (accessHasGuard(scop, id))
      anyGuard = true;
  }
  for (unsigned id : consumerIds) {
    if (accessHasGuard(scop, id))
      anyGuard = true;
  }
  if (!anyGuard)
    return "trivially_unguarded";
  return "not_analyzed";
}

static std::string classifyFifoDepthClass(llvm::StringRef scheduleOrderStatus,
                                          llvm::StringRef distanceClass) {
  if (scheduleOrderStatus != "ordered_relation_nonempty")
    return "pending_pair_order";
  if (distanceClass == "symbolic")
    return "symbolic";
  if (distanceClass == "constant" || distanceClass == "same_iteration")
    return "constant_distance";
  return "pending_predicate_analysis";
}

static std::string classifyDistanceClass(const PolyhedralDistanceVector &dist) {
  if (dist.source == PolyhedralDistanceSource::Unavailable)
    return "unknown";
  if (dist.isCompleteConstant)
    return "constant";
  if (dist.hasUnknown)
    return "symbolic";
  bool allZero = !dist.components.empty();
  for (const PolyhedralDistanceComponent &comp : dist.components) {
    if (comp.kind != PolyhedralDistanceComponentKind::Zero)
      allZero = false;
  }
  if (allZero && !dist.components.empty())
    return "same_iteration";
  return "symbolic";
}

static void collectWawBlockers(const PolyhedralScop &scop,
                               const PolyhedralProducerConsumerProof &proof,
                               llvm::SmallVectorImpl<unsigned> &out) {
  for (const PolyhedralWawDiagnostic &waw : scop.wawDiagnostics) {
    if (waw.status != PolyhedralWawStatus::Exists)
      continue;
    if (proof.memrefId >= 0 && waw.memrefId != proof.memrefId)
      continue;
    const bool touchesProducer =
        waw.srcStmtId == proof.producerStmtId ||
        waw.dstStmtId == proof.producerStmtId;
    const bool touchesConsumer =
        waw.srcStmtId == proof.consumerStmtId ||
        waw.dstStmtId == proof.consumerStmtId;
    if (touchesProducer || touchesConsumer)
      appendUnique(out, waw.wawId);
  }
}

static bool hasWarBlockerForPair(const PolyhedralScop &scop,
                                 unsigned producerStmtId,
                                 unsigned consumerStmtId, int memrefId) {
  for (const PolyhedralDependenceFact &fact : scop.dependenceFacts) {
    if (fact.kind != DependenceKind::WAR)
      continue;
    const bool touchesPair = fact.srcStmtId == producerStmtId ||
                             fact.dstStmtId == producerStmtId ||
                             fact.srcStmtId == consumerStmtId ||
                             fact.dstStmtId == consumerStmtId;
    if (!touchesPair)
      continue;
    if (memrefId >= 0) {
      bool touchesMemref = false;
      for (const PolyhedralAccess &access : scop.accessInstances) {
        if (access.memrefId != static_cast<unsigned>(memrefId))
          continue;
        if (access.stmtId == fact.srcStmtId ||
            access.stmtId == fact.dstStmtId)
          touchesMemref = true;
      }
      if (!touchesMemref)
        continue;
    }
    return true;
  }
  return false;
}

static void collectReductionInteractions(
    const PolyhedralScop &scop, unsigned producerStmtId,
    unsigned consumerStmtId, int memrefId,
    llvm::SmallVectorImpl<unsigned> &out) {
  for (const PolyhedralReductionCandidate &reduction : scop.reductions) {
    bool related = false;
    for (unsigned stmtId : reduction.stmtIds) {
      if (stmtId == producerStmtId || stmtId == consumerStmtId)
        related = true;
    }
    if (memrefId >= 0 && reduction.memrefId == memrefId)
      related = true;
    if (related)
      appendUnique(out, reduction.reductionId);
  }
}

static void collectBankingRequirements(const PolyhedralScop &scop, int memrefId,
                                       llvm::SmallVectorImpl<unsigned> &out) {
  if (memrefId < 0)
    return;
  for (const PolyhedralArrayBankingDiagnostic &banking :
       scop.arrayBankingDiagnostics) {
    if (banking.memrefId == memrefId)
      appendUnique(out, banking.bankingId);
  }
}

static std::string classifyProducerConsumerStatus(
    const PolyhedralProducerConsumerProof &proof) {
  if (!proof.wawBlockerIds.empty())
    return "blocked_by_waw";
  if (proof.hasWarBlocker)
    return "blocked_by_war";
  if (proof.scheduleOrderStatus == "untrusted_global_schedule" ||
      proof.scheduleOrderStatus == "trusted_order_unavailable")
    return "missing_pair_order";
  if (proof.scheduleOrderStatus == "missing_dependence_relation" ||
      proof.scheduleOrderStatus == "error")
    return "unsupported";
  if (proof.guardAlignmentStatus == "not_analyzed")
    return "pending_predicate_analysis";
  if (proof.scheduleOrderStatus == "ordered_relation_nonempty")
    return "ordered_dependence_exists";
  if (proof.scheduleOrderStatus == "ordered_relation_empty")
    return "no_ordered_dependence";
  return "unsupported";
}

static std::string classifyProofStatusV2(
    const PolyhedralProducerConsumerProof &proof) {
  if (!proof.wawBlockerIds.empty() || proof.hasWarBlocker)
    return stringifyProofStatusV2(PolyhedralProofStatusV2::Blocked);
  if (proof.scheduleOrderStatus == "untrusted_global_schedule")
    return stringifyProofStatusV2(
        PolyhedralProofStatusV2::UnknownUntrustedSchedule);
  if (proof.scheduleOrderStatus == "ordered_relation_empty")
    return stringifyProofStatusV2(PolyhedralProofStatusV2::Disproven);
  if (proof.scheduleOrderStatus == "ordered_relation_nonempty")
    return stringifyProofStatusV2(
        PolyhedralProofStatusV2::UnknownMissingEvidence);
  if (proof.guardAlignmentStatus == "not_analyzed")
    return stringifyProofStatusV2(PolyhedralProofStatusV2::UnknownSymbolic);
  return stringifyProofStatusV2(
      PolyhedralProofStatusV2::UnknownMissingEvidence);
}

static void updateScheduleTrustOrderedRelation(
    PolyhedralScop &scop, unsigned producerStmtId, unsigned consumerStmtId,
    const OwnedIslMap &orderedMap, bool available) {
  for (PolyhedralScheduleTrustFact &fact : scop.scheduleTrustFacts) {
    if (fact.srcStmtId != producerStmtId || fact.dstStmtId != consumerStmtId)
      continue;
    fact.relationAvailable = available && orderedMap.isValid();
#if STREAMHLS_ENABLE_POLYHEDRAL
    if (orderedMap.isValid())
      fact.orderedRelation = OwnedIslMap(orderedMap.copy());
#endif
    break;
  }
}

} // namespace

void mlir::streamhls::polyhedral::buildProducerConsumerProofs(
    PolyhedralScop &scop) {
  scop.producerConsumerProofs.clear();
  scop.producerConsumerSummary = PolyhedralProducerConsumerSummary{};

  unsigned nextProofId = 0;
  for (const PolyhedralDependenceFact &fact : scop.dependenceFacts) {
    if (fact.kind != DependenceKind::RAW)
      continue;

    PolyhedralProducerConsumerProof proof;
    proof.proofId = nextProofId++;
    proof.producerStmtId = fact.srcStmtId;
    proof.consumerStmtId = fact.dstStmtId;
    proof.dependenceFactId = fact.factId;
    proof.scheduleTrustId =
        findScheduleTrustFactId(scop, fact.srcStmtId, fact.dstStmtId);
    proof.dependenceRelationAvailable =
        fact.relationMap.isValid() &&
        fact.mapStatus == PolyhedralDependenceFactMapStatus::Available;
    proof.dependenceKindV2 = fact.dependenceKindV2;
    proof.dependenceCertainty = fact.dependenceCertainty;
    proof.dependenceSource = fact.dependenceSource;

    proof.memrefId =
        inferMemrefForRawPair(scop, fact.srcStmtId, fact.dstStmtId);
    proof.memrefName = memrefLabel(scop, proof.memrefId);
    collectAccessIdsForStmt(scop, fact.srcStmtId, AccessKind::MustWrite,
                             proof.producerAccessIds);
    collectAccessIdsForStmt(scop, fact.dstStmtId, AccessKind::Read,
                             proof.consumerAccessIds);

#if STREAMHLS_ENABLE_POLYHEDRAL
    OrderedDependenceResult ordered =
        computeOrderedDependence(scop, fact, scop.islCtxOwner);
    proof.scheduleOrderStatus = ordered.scheduleOrderStatus;
    proof.scheduleOrderRelationAvailable = ordered.scheduleOrderAvailable;
    proof.orderedDependenceRelationAvailable = ordered.orderedAvailable;
    if (ordered.orderedMap.isValid())
      proof.orderedDependenceRelation = std::move(ordered.orderedMap);
    updateScheduleTrustOrderedRelation(scop, fact.srcStmtId, fact.dstStmtId,
                                       proof.orderedDependenceRelation,
                                       proof.orderedDependenceRelationAvailable);
#else
    proof.scheduleOrderStatus = "trusted_order_unavailable";
#endif

    PolyhedralDistanceVector distance;
#if STREAMHLS_ENABLE_POLYHEDRAL
    if (proof.orderedDependenceRelationAvailable)
      distance = computeDependenceDistanceFromMap(
          proof.orderedDependenceRelation.get());
    else if (proof.dependenceRelationAvailable)
      distance = computeDependenceDistanceFromMap(fact.relationMap.get());
    else
      distance = computeDependenceDistanceVector(fact.relationText);
#else
    distance = computeDependenceDistanceVector(fact.relationText);
#endif
    proof.distanceClass = classifyDistanceClass(distance);
    for (const PolyhedralDistanceComponent &comp : distance.components) {
      if (comp.kind == PolyhedralDistanceComponentKind::Constant ||
          comp.kind == PolyhedralDistanceComponentKind::Zero)
        proof.constantDistance.push_back(comp.value);
    }

    proof.tokenDomainStatus = "not_analyzed";
    proof.guardAlignmentStatus =
        classifyGuardAlignment(scop, proof.producerAccessIds,
                               proof.consumerAccessIds);
    proof.fifoDepthClass = classifyFifoDepthClass(proof.scheduleOrderStatus,
                                                  proof.distanceClass);

    collectWawBlockers(scop, proof, proof.wawBlockerIds);
    proof.hasWarBlocker = hasWarBlockerForPair(
        scop, proof.producerStmtId, proof.consumerStmtId, proof.memrefId);
    collectReductionInteractions(scop, proof.producerStmtId,
                                 proof.consumerStmtId, proof.memrefId,
                                 proof.reductionInteractionIds);
    collectBankingRequirements(scop, proof.memrefId,
                               proof.bankingRequirementIds);

    proof.producerConsumerStatus = classifyProducerConsumerStatus(proof);
    proof.proofStatusV2 = classifyProofStatusV2(proof);

    proof.evidenceRefs.push_back({"dependence_fact", fact.factId});
    if (proof.scheduleTrustId)
      proof.evidenceRefs.push_back(
          {"schedule_trust", *proof.scheduleTrustId});
    for (unsigned wawId : proof.wawBlockerIds)
      proof.evidenceRefs.push_back({"waw_diagnostic", wawId});
    for (unsigned bankingId : proof.bankingRequirementIds)
      proof.evidenceRefs.push_back({"banking_diagnostic", bankingId});
    for (unsigned reductionId : proof.reductionInteractionIds)
      proof.evidenceRefs.push_back({"reduction", reductionId});

    scop.producerConsumerProofs.push_back(std::move(proof));
  }

  finalizeProducerConsumerSummary(scop);
}

void mlir::streamhls::polyhedral::finalizeProducerConsumerSummary(
    PolyhedralScop &scop) {
  PolyhedralProducerConsumerSummary &summary = scop.producerConsumerSummary;
  summary = PolyhedralProducerConsumerSummary{};
  summary.proofCount = scop.producerConsumerProofs.size();

  for (const PolyhedralProducerConsumerProof &proof :
       scop.producerConsumerProofs) {
    if (proof.scheduleOrderStatus == "ordered_relation_nonempty")
      ++summary.orderedDependenceCount;
    if (proof.scheduleOrderStatus == "trusted_order_unavailable" ||
        proof.scheduleOrderStatus == "untrusted_global_schedule")
      ++summary.missingPairOrderCount;
    if (!proof.wawBlockerIds.empty())
      ++summary.blockedByWawCount;
    if (proof.hasWarBlocker)
      ++summary.blockedByWarCount;
    if (proof.guardAlignmentStatus == "not_analyzed")
      ++summary.unknownPredicateCount;
    if (proof.distanceClass == "constant" ||
        proof.distanceClass == "same_iteration")
      ++summary.constantDistanceCount;
    if (proof.distanceClass == "symbolic")
      ++summary.symbolicDistanceCount;
  }

  summary.readyForPredicateAnalysis =
      summary.proofCount > 0 && summary.orderedDependenceCount > 0;

  summary.readyForHlsStreamPlan = false;
  if (summary.proofCount == 0)
    summary.blockingReasons.push_back("no producer-consumer proofs");
  if (summary.orderedDependenceCount == 0)
    summary.blockingReasons.push_back("no ordered dependence relations");
  if (summary.unknownPredicateCount > 0)
    summary.blockingReasons.push_back(
        "guarded accesses need predicate analysis");
  if (summary.blockedByWawCount > 0 || summary.blockedByWarCount > 0)
    summary.blockingReasons.push_back("hazard blockers remain");
  summary.blockingReasons.push_back("token domain not analyzed");
}
