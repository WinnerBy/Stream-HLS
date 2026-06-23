#include "streamhls/Analysis/Polyhedral/PolyhedralPartition.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralAccessFootprint.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyPartitionRecommendation(
    PolyhedralPartitionRecommendation rec) {
  switch (rec) {
  case PolyhedralPartitionRecommendation::KeepFused:
    return "keep_fused";
  case PolyhedralPartitionRecommendation::SplitProducerConsumer:
    return "split_producer_consumer";
  case PolyhedralPartitionRecommendation::IsolateReduction:
    return "isolate_reduction";
  case PolyhedralPartitionRecommendation::BroadcastFanout:
    return "broadcast_fanout";
  case PolyhedralPartitionRecommendation::MemoryBackedEdge:
    return "memory_backed_edge";
  case PolyhedralPartitionRecommendation::AvoidPartition:
    return "avoid_partition";
  case PolyhedralPartitionRecommendation::Unknown:
    return "unknown";
  }
  return "unknown";
}

const char *mlir::streamhls::polyhedral::stringifyPartitionConfidence(
    PolyhedralPartitionConfidence conf) {
  switch (conf) {
  case PolyhedralPartitionConfidence::High:
    return "high";
  case PolyhedralPartitionConfidence::Medium:
    return "medium";
  case PolyhedralPartitionConfidence::Low:
    return "low";
  }
  return "low";
}

namespace {

static void appendUnique(llvm::SmallVectorImpl<unsigned> &values,
                         unsigned value) {
  if (!llvm::is_contained(values, value))
    values.push_back(value);
}

static bool memrefHasWawHazard(const PolyhedralScop &scop,
                               const PolyhedralDataflowGraph &pdfg,
                               int memrefId) {
  if (memrefId < 0)
    return false;
  return memrefHasFootprintRefinedWawHazard(
      scop, pdfg, static_cast<unsigned>(memrefId));
}

static bool edgeDependsOnExperimentalWar(const PolyhedralDataflowEdge &edge) {
  return edge.kind == PolyhedralDataflowEdgeKind::WAR;
}

static bool isReductionSelfEdge(const PolyhedralDataflowEdge &edge,
                                const PolyhedralScop &scop) {
  if (edge.srcNodeId != edge.dstNodeId ||
      edge.kind != PolyhedralDataflowEdgeKind::RAW)
    return false;
  for (const PolyhedralReductionCandidate &reduction : scop.reductions) {
    if (reduction.nodeId == edge.srcNodeId &&
        reduction.memrefId == edge.memrefId)
      return true;
  }
  return false;
}

static bool isAccumulatorReductionKind(PolyhedralReductionKind kind) {
  switch (kind) {
  case PolyhedralReductionKind::ReadModifyWrite:
  case PolyhedralReductionKind::LoopCarriedAccumulator:
  case PolyhedralReductionKind::PartialSumStreamCandidate:
  case PolyhedralReductionKind::InitUpdateFinalCandidate:
    return true;
  default:
    return false;
  }
}

static PolyhedralPartitionOpportunity makeOpportunity(
    unsigned id, PolyhedralPartitionRecommendation recommendation,
    PolyhedralPartitionConfidence confidence, llvm::StringRef reason,
    llvm::StringRef evidence, bool coverageComplete, bool blockedByWaw,
    bool blockedByUnsupported, bool experimentalWar) {
  PolyhedralPartitionOpportunity opp;
  opp.opportunityId = id;
  opp.recommendation = recommendation;
  opp.confidence = confidence;
  opp.reason = reason.str();
  opp.evidenceSummary = evidence.str();
  opp.coverageComplete = coverageComplete;
  opp.blockedByWawHazard = blockedByWaw;
  opp.blockedByUnsupported = blockedByUnsupported;
  opp.dependsOnExperimentalWar = experimentalWar;
  return opp;
}

static void incrementPartitionCount(PolyhedralPartitionOpportunityCounts &counts,
                                  PolyhedralPartitionRecommendation rec) {
  switch (rec) {
  case PolyhedralPartitionRecommendation::SplitProducerConsumer:
    ++counts.splitProducerConsumer;
    break;
  case PolyhedralPartitionRecommendation::KeepFused:
    ++counts.keepFused;
    break;
  case PolyhedralPartitionRecommendation::IsolateReduction:
    ++counts.isolateReduction;
    break;
  case PolyhedralPartitionRecommendation::BroadcastFanout:
    ++counts.broadcastFanout;
    break;
  case PolyhedralPartitionRecommendation::MemoryBackedEdge:
    ++counts.memoryBackedEdge;
    break;
  case PolyhedralPartitionRecommendation::AvoidPartition:
    ++counts.avoidPartition;
    break;
  case PolyhedralPartitionRecommendation::Unknown:
    ++counts.unknown;
    break;
  }
}

} // namespace

llvm::SmallVector<PolyhedralPartitionOpportunity, 16>
mlir::streamhls::polyhedral::detectPolyhedralPartitionOpportunities(
    const PolyhedralScop &scop, const PolyhedralDataflowGraph &pdfg) {
  llvm::SmallVector<PolyhedralPartitionOpportunity, 16> opportunities;
  unsigned nextId = 0;
  bool coverageComplete = scop.coverage.skippedInstances == 0 &&
                          scop.islUnionSkipped == 0 &&
                          pdfg.features.coverageComplete;

  for (const PolyhedralDataflowEdge &edge : pdfg.edges) {
    bool wawHazard =
        edge.memrefId >= 0 &&
        memrefHasWawHazard(scop, pdfg, edge.memrefId);
    bool experimentalWar = edgeDependsOnExperimentalWar(edge);
    bool blockedUnsupported = edge.hasUnsupported || edge.hasGuard;

    if (!coverageComplete || wawHazard ||
        edge.attributionStatus == PolyhedralEdgeAttributionStatus::Unattributed ||
        edge.completeness != "complete") {
      if (edge.kind == PolyhedralDataflowEdgeKind::RAW &&
          edge.srcNodeId != edge.dstNodeId) {
        PolyhedralPartitionOpportunity opp = makeOpportunity(
            nextId++, PolyhedralPartitionRecommendation::AvoidPartition,
            PolyhedralPartitionConfidence::Medium,
            "dependence or hazard blocks safe producer-consumer split",
            "edge=" + std::to_string(edge.edgeId) + " kind=RAW completeness=" +
                edge.completeness,
            coverageComplete, wawHazard, !coverageComplete, experimentalWar);
        appendUnique(opp.nodeIds, edge.srcNodeId);
        appendUnique(opp.nodeIds, edge.dstNodeId);
        appendUnique(opp.edgeIds, edge.edgeId);
        if (edge.memrefId >= 0)
          appendUnique(opp.memrefIds, static_cast<unsigned>(edge.memrefId));
        opportunities.push_back(std::move(opp));
      }
      continue;
    }

    if (edge.kind == PolyhedralDataflowEdgeKind::RAW) {
      if (edge.srcNodeId != edge.dstNodeId &&
          edge.attributionStatus == PolyhedralEdgeAttributionStatus::Exact &&
          !wawHazard && !isReductionSelfEdge(edge, scop) &&
          (edge.fifoCandidate == PolyhedralFifoCandidate::Yes ||
           edge.fifoCandidate == PolyhedralFifoCandidate::Maybe)) {
        PolyhedralPartitionConfidence conf = PolyhedralPartitionConfidence::Low;
        if (edge.fifoCandidate == PolyhedralFifoCandidate::Yes && !edge.hasGuard &&
            !edge.requiresBroadcast && edge.distanceIsIslBacked &&
            edge.distanceIsCompleteConstant)
          conf = PolyhedralPartitionConfidence::High;
        else if (edge.fifoCandidate == PolyhedralFifoCandidate::Yes &&
                 !edge.hasGuard && !edge.requiresBroadcast &&
                 edge.distanceIsIslBacked)
          conf = PolyhedralPartitionConfidence::Medium;
        else if (edge.fifoCandidate == PolyhedralFifoCandidate::Yes &&
                 !edge.hasGuard && !edge.requiresBroadcast)
          conf = PolyhedralPartitionConfidence::Medium;
        else if (edge.attributionStatus ==
                 PolyhedralEdgeAttributionStatus::Exact)
          conf = PolyhedralPartitionConfidence::Medium;

        PolyhedralPartitionOpportunity opp = makeOpportunity(
            nextId++, PolyhedralPartitionRecommendation::SplitProducerConsumer,
            conf,
            "exact RAW producer-consumer with FIFO opportunity",
            "edge=" + std::to_string(edge.edgeId) +
                " fifo=" + stringifyFifoCandidate(edge.fifoCandidate) +
                " streamability=" + stringifyStreamability(edge.streamability),
            coverageComplete, false, false, experimentalWar);
        appendUnique(opp.nodeIds, edge.srcNodeId);
        appendUnique(opp.nodeIds, edge.dstNodeId);
        appendUnique(opp.edgeIds, edge.edgeId);
        if (edge.memrefId >= 0)
          appendUnique(opp.memrefIds, static_cast<unsigned>(edge.memrefId));
        opportunities.push_back(std::move(opp));
        continue;
      }

      if (edge.srcNodeId == edge.dstNodeId ||
          isReductionSelfEdge(edge, scop) ||
          edge.fifoCandidate == PolyhedralFifoCandidate::No) {
        PolyhedralPartitionOpportunity opp = makeOpportunity(
            nextId++, PolyhedralPartitionRecommendation::KeepFused,
            PolyhedralPartitionConfidence::Medium,
            "local or accumulator self-dependence; direct FIFO split not beneficial",
            "edge=" + std::to_string(edge.edgeId) +
                " fifo=" + stringifyFifoCandidate(edge.fifoCandidate),
            coverageComplete, wawHazard, blockedUnsupported, experimentalWar);
        appendUnique(opp.nodeIds, edge.srcNodeId);
        if (edge.srcNodeId != edge.dstNodeId)
          appendUnique(opp.nodeIds, edge.dstNodeId);
        appendUnique(opp.edgeIds, edge.edgeId);
        if (edge.memrefId >= 0)
          appendUnique(opp.memrefIds, static_cast<unsigned>(edge.memrefId));
        opportunities.push_back(std::move(opp));
        continue;
      }
    }

    if (edge.kind == PolyhedralDataflowEdgeKind::MemoryReuse &&
        edge.requiresBroadcast) {
      std::string fanoutReason =
          "fanout/broadcast memory reuse across multiple consumers";
      std::string fanoutEvidence =
          "edge=" + std::to_string(edge.edgeId) +
          " producer_count=" + std::to_string(edge.producerCount) +
          " consumer_count=" + std::to_string(edge.consumerCount);
      if (!edge.fanoutFootprintClass.empty()) {
        fanoutReason += "; footprint=" + edge.fanoutFootprintClass;
        fanoutEvidence += " footprint_class=" + edge.fanoutFootprintClass;
      }
      PolyhedralPartitionOpportunity opp = makeOpportunity(
          nextId++, PolyhedralPartitionRecommendation::BroadcastFanout,
          edge.memrefId >= 0 ? PolyhedralPartitionConfidence::Medium
                             : PolyhedralPartitionConfidence::Low,
          fanoutReason, fanoutEvidence, coverageComplete, wawHazard,
          blockedUnsupported, experimentalWar);
      appendUnique(opp.nodeIds, edge.srcNodeId);
      appendUnique(opp.nodeIds, edge.dstNodeId);
      appendUnique(opp.edgeIds, edge.edgeId);
      if (edge.memrefId >= 0)
        appendUnique(opp.memrefIds, static_cast<unsigned>(edge.memrefId));
      opportunities.push_back(std::move(opp));
      continue;
    }

    if (edge.fifoCandidate == PolyhedralFifoCandidate::No ||
        edge.kind == PolyhedralDataflowEdgeKind::WAR ||
        edge.kind == PolyhedralDataflowEdgeKind::WAW ||
        edge.attributionStatus == PolyhedralEdgeAttributionStatus::Ambiguous ||
        wawHazard) {
      PolyhedralPartitionOpportunity opp = makeOpportunity(
          nextId++, PolyhedralPartitionRecommendation::MemoryBackedEdge,
          PolyhedralPartitionConfidence::Medium,
          "edge not FIFO-suitable; recommend memory-backed communication",
          "edge=" + std::to_string(edge.edgeId) +
              " kind=" + stringifyDataflowEdgeKind(edge.kind) +
              " fifo=" + stringifyFifoCandidate(edge.fifoCandidate),
          coverageComplete, wawHazard, blockedUnsupported, experimentalWar);
      appendUnique(opp.nodeIds, edge.srcNodeId);
      appendUnique(opp.nodeIds, edge.dstNodeId);
      appendUnique(opp.edgeIds, edge.edgeId);
      if (edge.memrefId >= 0)
        appendUnique(opp.memrefIds, static_cast<unsigned>(edge.memrefId));
      opportunities.push_back(std::move(opp));
    }
  }

  for (const PolyhedralReductionCandidate &reduction : scop.reductions) {
    if (!isAccumulatorReductionKind(reduction.kind))
      continue;

    PolyhedralPartitionConfidence conf = PolyhedralPartitionConfidence::Low;
    switch (reduction.legalityStatus) {
    case PolyhedralReductionLegalityStatus::Isolatable:
      conf = PolyhedralPartitionConfidence::High;
      break;
    case PolyhedralReductionLegalityStatus::MaybeIsolatable:
      conf = PolyhedralPartitionConfidence::Medium;
      break;
    case PolyhedralReductionLegalityStatus::Blocked:
      conf = PolyhedralPartitionConfidence::Low;
      break;
    case PolyhedralReductionLegalityStatus::Unknown:
      conf = PolyhedralPartitionConfidence::Low;
      break;
    }

    std::string evidence = "reduction=" + std::to_string(reduction.reductionId) +
                           " kind=" + stringifyReductionKind(reduction.kind) +
                           " op=" + stringifyAccumulatorOpKind(reduction.opKind) +
                           " legality=" +
                           stringifyReductionLegalityStatus(reduction.legalityStatus);
    if (!reduction.blockerClass.empty())
      evidence += " blocker=" + reduction.blockerClass;

    PolyhedralPartitionOpportunity opp = makeOpportunity(
        nextId++, PolyhedralPartitionRecommendation::IsolateReduction, conf,
        reduction.legalityReason.empty()
            ? "accumulator/reduction node may benefit from isolation"
            : reduction.legalityReason,
        evidence, coverageComplete, reduction.hasWawHazard,
        reduction.hasUnsupported, reduction.hasWarHazard);
    appendUnique(opp.nodeIds, reduction.nodeId);
    appendUnique(opp.reductionIds, reduction.reductionId);
    if (reduction.memrefId >= 0)
      appendUnique(opp.memrefIds, static_cast<unsigned>(reduction.memrefId));
    opportunities.push_back(std::move(opp));
  }

  for (const PolyhedralArrayBankingDiagnostic &banking :
       scop.arrayBankingDiagnostics) {
    if (banking.status == PolyhedralBankingLegalityStatus::Unknown)
      continue;

    PolyhedralPartitionConfidence conf = PolyhedralPartitionConfidence::Low;
    switch (banking.status) {
    case PolyhedralBankingLegalityStatus::Bankable:
      conf = PolyhedralPartitionConfidence::High;
      break;
    case PolyhedralBankingLegalityStatus::MaybeBankable:
      conf = PolyhedralPartitionConfidence::Medium;
      break;
    case PolyhedralBankingLegalityStatus::Blocked:
      conf = PolyhedralPartitionConfidence::Low;
      break;
    case PolyhedralBankingLegalityStatus::Unknown:
      break;
    }

    PolyhedralPartitionRecommendation rec =
        banking.readConflictClass == "broadcast_candidate"
            ? PolyhedralPartitionRecommendation::BroadcastFanout
            : PolyhedralPartitionRecommendation::MemoryBackedEdge;

    std::string evidence =
        "banking=" + std::to_string(banking.bankingId) + " memref=M" +
        std::to_string(banking.memrefId) + " status=" +
        stringifyBankingLegalityStatus(banking.status);
    if (banking.suggestedDim >= 0)
      evidence += " dim=" + std::to_string(banking.suggestedDim);
    if (!banking.blockerClass.empty())
      evidence += " blocker=" + banking.blockerClass;

    PolyhedralPartitionOpportunity opp = makeOpportunity(
        nextId++, rec, conf, banking.reason, evidence, coverageComplete,
        banking.blockerClass == "waw_exists",
        banking.blockerClass == "unconverted_guard", false);
    if (banking.memrefId >= 0)
      appendUnique(opp.memrefIds, static_cast<unsigned>(banking.memrefId));
    opportunities.push_back(std::move(opp));
  }

  if (!coverageComplete) {
    PolyhedralPartitionOpportunity opp = makeOpportunity(
        nextId++, PolyhedralPartitionRecommendation::AvoidPartition,
        PolyhedralPartitionConfidence::High,
        "incomplete polyhedral coverage blocks partition recommendations",
        "skipped_instances=" + std::to_string(scop.coverage.skippedInstances),
        false, false, true, false);
    opportunities.push_back(std::move(opp));
  }

  if (pdfg.features.multiWriterMemrefCount > 0) {
    PolyhedralPartitionOpportunity opp = makeOpportunity(
        nextId++, PolyhedralPartitionRecommendation::AvoidPartition,
        PolyhedralPartitionConfidence::Medium,
        "unresolved multi-writer WAW hazards block confident partition split",
        "multi_writer_memref_count=" +
            std::to_string(pdfg.features.multiWriterMemrefCount),
        coverageComplete, true, false, false);
    opportunities.push_back(std::move(opp));
  }

  return opportunities;
}

PolyhedralDseFeatures mlir::streamhls::polyhedral::computePolyhedralDseFeatures(
    const PolyhedralScop &scop,
    llvm::ArrayRef<PolyhedralPartitionOpportunity> opportunities) {
  PolyhedralDseFeatures features;
  features.kernel = scop.functionName;
  features.sourceKind = scop.sourceKind;
  features.validationMode = scop.validationMode;
  features.coverageComplete = scop.coverage.skippedInstances == 0 &&
                              scop.islUnionSkipped == 0;
  features.stmtCount = scop.statements.size();
  features.originalAccessCount = scop.originalAccesses.size();
  features.accessInstanceCount = scop.accessInstances.size();

  if (scop.dataflowGraph.enabled) {
    const PolyhedralDataflowFeatures &pdfg = scop.dataflowGraph.features;
    features.nodeCount = pdfg.nodeCount;
    features.edgeCount = pdfg.edgeCount;
    features.exactAttributedEdgeCount = pdfg.exactAttributedEdgeCount;
    features.ambiguousAttributedEdgeCount = pdfg.ambiguousAttributedEdgeCount;
    features.unattributedEdgeCount = pdfg.unattributedEdgeCount;
    features.fifoCandidateCount = pdfg.fifoCandidateCount;
    features.maybeFifoCandidateCount = pdfg.maybeFifoCandidateCount;
    features.nonFifoCandidateCount = pdfg.nonFifoCandidateCount;
    features.reductionCandidateCount = pdfg.reductionCandidateCount;
    features.readModifyWriteCount = pdfg.readModifyWriteCount;
    features.loopCarriedAccumulatorCount = pdfg.loopCarriedAccumulatorCount;
    features.partialSumStreamCandidateCount =
        pdfg.partialSumStreamCandidateCount;
    features.fanoutEdgeCount = pdfg.fanoutEdgeCount;
    features.wawHazardCandidateCount = pdfg.wawHazardCandidateCount;
    features.islDistanceEdgeCount =
        pdfg.islDistanceEdgeCount + pdfg.islReparsedDistanceEdgeCount;
    features.textFallbackDistanceEdgeCount = pdfg.textFallbackDistanceEdgeCount;
    features.completeConstantDistanceEdgeCount =
        pdfg.completeConstantDistanceEdgeCount;
    features.unknownDistanceEdgeCount = pdfg.unknownDistanceEdgeCount;
    for (const auto &entry : pdfg.unsupportedReasonHistogram)
      features.unsupportedReasonHistogram[entry.first()] = entry.second;
    applyFootprintDseFeatures(features, scop);
  }

  for (const auto &entry : scop.coverage.unsupportedReasonHistogram) {
    if (!features.unsupportedReasonHistogram.count(entry.first))
      features.unsupportedReasonHistogram[entry.first] = entry.second;
    else
      features.unsupportedReasonHistogram[entry.first] += entry.second;
  }

  for (const PolyhedralPartitionOpportunity &opp : opportunities)
    incrementPartitionCount(features.partitionOpportunities, opp.recommendation);

  return features;
}
