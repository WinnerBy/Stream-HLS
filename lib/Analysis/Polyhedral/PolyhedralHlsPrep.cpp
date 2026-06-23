#include "streamhls/Analysis/Polyhedral/PolyhedralHlsPrep.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralPartition.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir::streamhls::polyhedral;

static bool isAccumulatorReductionKind(PolyhedralReductionKind kind) {
  switch (kind) {
  case PolyhedralReductionKind::ReadModifyWrite:
  case PolyhedralReductionKind::LoopCarriedAccumulator:
  case PolyhedralReductionKind::InitUpdateFinalCandidate:
  case PolyhedralReductionKind::PrivateScalarCandidate:
  case PolyhedralReductionKind::PartialSumStreamCandidate:
    return true;
  case PolyhedralReductionKind::NotReduction:
  case PolyhedralReductionKind::SameMemrefReadWrite:
  case PolyhedralReductionKind::UnknownReduction:
    return false;
  }
  return false;
}

const char *mlir::streamhls::polyhedral::stringifyHlsPrepOutputKind(
    PolyhedralHlsPrepOutputKind kind) {
  switch (kind) {
  case PolyhedralHlsPrepOutputKind::AnnotationOnly:
    return "annotation_only";
  case PolyhedralHlsPrepOutputKind::JsonSidecar:
    return "json_sidecar";
  case PolyhedralHlsPrepOutputKind::PreparedMlir:
    return "prepared_mlir";
  case PolyhedralHlsPrepOutputKind::IndependentFlowCandidate:
    return "independent_flow_candidate";
  }
  return "json_sidecar";
}

const char *mlir::streamhls::polyhedral::stringifyHlsPrepReadiness(
    PolyhedralHlsPrepReadiness readiness) {
  switch (readiness) {
  case PolyhedralHlsPrepReadiness::Ready:
    return "ready";
  case PolyhedralHlsPrepReadiness::Partial:
    return "partial";
  case PolyhedralHlsPrepReadiness::Experimental:
    return "experimental";
  case PolyhedralHlsPrepReadiness::NotReady:
    return "not_ready";
  }
  return "not_ready";
}

namespace {

static void appendUnique(llvm::SmallVectorImpl<unsigned> &values,
                         unsigned value) {
  if (!llvm::is_contained(values, value))
    values.push_back(value);
}

static std::string readinessForOpportunity(
    const PolyhedralPartitionOpportunity &opportunity) {
  if (opportunity.blockedByUnsupported || !opportunity.coverageComplete)
    return "not_ready";
  if (opportunity.blockedByWawHazard || opportunity.dependsOnExperimentalWar)
    return "experimental";
  if (opportunity.confidence == PolyhedralPartitionConfidence::High)
    return "ready";
  return "partial";
}

static std::string hintKindForRecommendation(
    PolyhedralPartitionRecommendation recommendation) {
  switch (recommendation) {
  case PolyhedralPartitionRecommendation::SplitProducerConsumer:
    return "node_partition";
  case PolyhedralPartitionRecommendation::IsolateReduction:
    return "reduction";
  case PolyhedralPartitionRecommendation::BroadcastFanout:
    return "broadcast";
  case PolyhedralPartitionRecommendation::MemoryBackedEdge:
    return "memory_backed";
  case PolyhedralPartitionRecommendation::KeepFused:
    return "keep_fused";
  case PolyhedralPartitionRecommendation::AvoidPartition:
    return "avoid_partition";
  case PolyhedralPartitionRecommendation::Unknown:
    return "unknown";
  }
  return "unknown";
}

static void copyIds(const PolyhedralPartitionOpportunity &opportunity,
                    PolyhedralHlsPrepHint &hint) {
  for (unsigned id : opportunity.nodeIds)
    appendUnique(hint.nodeIds, id);
  for (unsigned id : opportunity.edgeIds)
    appendUnique(hint.edgeIds, id);
  for (unsigned id : opportunity.memrefIds)
    appendUnique(hint.memrefIds, id);
  for (unsigned id : opportunity.reductionIds)
    appendUnique(hint.reductionIds, id);
}

static void addHint(PolyhedralHlsPrepPlan &plan, std::string kind,
                    std::string recommendation, std::string readiness,
                    std::string confidence, std::string reason,
                    llvm::ArrayRef<unsigned> nodes = {},
                    llvm::ArrayRef<unsigned> edges = {},
                    llvm::ArrayRef<unsigned> memrefs = {},
                    llvm::ArrayRef<unsigned> reductions = {}) {
  PolyhedralHlsPrepHint hint;
  hint.hintId = plan.hints.size();
  hint.kind = std::move(kind);
  hint.recommendation = std::move(recommendation);
  hint.readiness = std::move(readiness);
  hint.confidence = std::move(confidence);
  hint.reason = std::move(reason);
  for (unsigned id : nodes)
    appendUnique(hint.nodeIds, id);
  for (unsigned id : edges)
    appendUnique(hint.edgeIds, id);
  for (unsigned id : memrefs)
    appendUnique(hint.memrefIds, id);
  for (unsigned id : reductions)
    appendUnique(hint.reductionIds, id);
  plan.hints.push_back(std::move(hint));
}

} // namespace

PolyhedralHlsPrepPlan
mlir::streamhls::polyhedral::buildPolyhedralHlsPrepPlan(
    const PolyhedralScop &scop) {
  PolyhedralHlsPrepPlan plan;
  plan.recommendedOutputs.push_back("json_sidecar");
  plan.recommendedOutputs.push_back("annotation_only");
  plan.recommendedOutputs.push_back("prepared_mlir_future");

  bool coverageComplete = scop.coverage.skippedInstances == 0 &&
                          scop.islUnionSkipped == 0 &&
                          scop.dataflowGraph.features.coverageComplete;
  bool hasBlockingHazard =
      scop.dataflowGraph.features.wawHazardCandidateCount > 0 ||
      scop.dataflowGraph.features.multiWriterMemrefCount > 0;
  bool hasUnsupported = !coverageComplete ||
                        !scop.coverage.unsupportedReasonHistogram.empty();
  unsigned readyHints = 0;
  unsigned partialHints = 0;
  unsigned experimentalHints = 0;

  for (const PolyhedralPartitionOpportunity &opportunity :
       scop.partitionOpportunities) {
    PolyhedralHlsPrepHint hint;
    hint.hintId = plan.hints.size();
    hint.kind = hintKindForRecommendation(opportunity.recommendation);
    hint.recommendation =
        stringifyPartitionRecommendation(opportunity.recommendation);
    hint.readiness = readinessForOpportunity(opportunity);
    hint.confidence = stringifyPartitionConfidence(opportunity.confidence);
    hint.reason = opportunity.reason + "; evidence: " +
                  opportunity.evidenceSummary;
    copyIds(opportunity, hint);

    if (hint.readiness == "ready")
      ++readyHints;
    else if (hint.readiness == "partial")
      ++partialHints;
    else if (hint.readiness == "experimental")
      ++experimentalHints;
    plan.hints.push_back(std::move(hint));
  }

  for (const PolyhedralDataflowEdge &edge : scop.dataflowGraph.edges) {
    if (edge.fifoCandidate != PolyhedralFifoCandidate::Yes &&
        edge.fifoCandidate != PolyhedralFifoCandidate::Maybe)
      continue;
    std::string readiness =
        edge.fifoCandidate == PolyhedralFifoCandidate::Yes ? "ready"
                                                           : "partial";
    llvm::SmallVector<unsigned, 1> memrefs;
    if (edge.memrefId >= 0)
      memrefs.push_back(static_cast<unsigned>(edge.memrefId));
    addHint(plan, "fifo", stringifyFifoCandidate(edge.fifoCandidate),
            readiness, edge.fifoCandidate == PolyhedralFifoCandidate::Yes
                           ? "high"
                           : "medium",
            edge.fifoReason, {edge.srcNodeId, edge.dstNodeId},
            {edge.edgeId}, memrefs);
  }

  for (const PolyhedralReductionCandidate &reduction : scop.reductions) {
    if (!isAccumulatorReductionKind(reduction.kind) &&
        reduction.kind != PolyhedralReductionKind::PartialSumStreamCandidate)
      continue;
    llvm::SmallVector<unsigned, 1> memrefs;
    if (reduction.memrefId >= 0)
      memrefs.push_back(static_cast<unsigned>(reduction.memrefId));

    std::string readiness = "experimental";
    std::string confidence = "low";
    switch (reduction.legalityStatus) {
    case PolyhedralReductionLegalityStatus::Isolatable:
      readiness = "partial";
      confidence = "medium";
      break;
    case PolyhedralReductionLegalityStatus::MaybeIsolatable:
      readiness = "experimental";
      confidence = "medium";
      break;
    case PolyhedralReductionLegalityStatus::Blocked:
      readiness = "not_ready";
      confidence = "high";
      break;
    case PolyhedralReductionLegalityStatus::Unknown:
      break;
    }

    std::string reason = reduction.legalityReason.empty()
                             ? reduction.reason
                             : reduction.legalityReason;
    addHint(plan, "reduction",
            stringifyReductionLegalityStatus(reduction.legalityStatus),
            readiness, confidence, reason, {reduction.nodeId}, {}, memrefs,
            {reduction.reductionId});
    if (reduction.kind == PolyhedralReductionKind::PartialSumStreamCandidate)
      ++experimentalHints;
    else if (reduction.legalityStatus ==
             PolyhedralReductionLegalityStatus::Isolatable)
      ++readyHints;
    else
      ++experimentalHints;
  }

  for (const PolyhedralArrayBankingDiagnostic &banking :
       scop.arrayBankingDiagnostics) {
    if (banking.status == PolyhedralBankingLegalityStatus::Unknown)
      continue;
    llvm::SmallVector<unsigned, 1> memrefs;
    if (banking.memrefId >= 0)
      memrefs.push_back(static_cast<unsigned>(banking.memrefId));

    std::string readiness = "experimental";
    std::string confidence = "low";
    switch (banking.status) {
    case PolyhedralBankingLegalityStatus::Bankable:
      readiness = "partial";
      confidence = "medium";
      break;
    case PolyhedralBankingLegalityStatus::MaybeBankable:
      readiness = "experimental";
      confidence = "medium";
      break;
    case PolyhedralBankingLegalityStatus::Blocked:
      readiness = "not_ready";
      confidence = "high";
      break;
    case PolyhedralBankingLegalityStatus::Unknown:
      break;
    }

    std::string action = stringifyBankingLegalityStatus(banking.status);
    if (banking.suggestedDim >= 0)
      action += "_dim" + std::to_string(banking.suggestedDim);

    addHint(plan, "array_banking", action, readiness, confidence,
            banking.reason, {}, {}, memrefs);
    if (banking.status == PolyhedralBankingLegalityStatus::Bankable)
      ++partialHints;
    else
      ++experimentalHints;
  }

  addHint(plan, "json_sidecar", "export_pdfg_and_dse_features", "partial",
          "medium",
          "stable sidepath JSON export is available; optimization readiness "
          "depends on dependence/distance evidence quality");
  addHint(plan, "annotation_only", "future_mlir_attributes", "partial",
          "medium",
          "partition/fifo/reduction facts can be lowered to MLIR attributes in "
          "an opt-in future pass");
  addHint(plan, "prepared_mlir", "future_marker_ir", "experimental", "low",
          "prepared polyhedral_hls IR is a design target, not implemented");

  if (!coverageComplete)
    plan.overallReadiness = "not_ready";
  else if (hasBlockingHazard || experimentalHints > readyHints)
    plan.overallReadiness = "experimental";
  else if (hasUnsupported || partialHints > 0 || experimentalHints > 0)
    plan.overallReadiness = "partial";
  else
    plan.overallReadiness = "ready";

  plan.strategySummary =
      "Use JSON sidecar for immediate DSE/regression, annotation-only metadata "
      "for opt-in Stream-HLS consumption, and defer prepared MLIR or an "
      "independent flow until partition/reduction legality is validated.";
  return plan;
}
