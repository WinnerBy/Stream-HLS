#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceFact.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralFlowWawDiagnostics.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScheduleTree.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyDependenceKindV2(
    PolyhedralDependenceKindV2 kind) {
  switch (kind) {
  case PolyhedralDependenceKindV2::RAWMust:
    return "RAWMust";
  case PolyhedralDependenceKindV2::RAWMay:
    return "RAWMay";
  case PolyhedralDependenceKindV2::WARMust:
    return "WARMust";
  case PolyhedralDependenceKindV2::WARMay:
    return "WARMay";
  case PolyhedralDependenceKindV2::WAWStructural:
    return "WAWStructural";
  case PolyhedralDependenceKindV2::WAWFlowStrict:
    return "WAWFlowStrict";
  case PolyhedralDependenceKindV2::WAWFlowMay:
    return "WAWFlowMay";
  case PolyhedralDependenceKindV2::ReductionCandidate:
    return "ReductionCandidate";
  case PolyhedralDependenceKindV2::MemoryReuse:
    return "MemoryReuse";
  case PolyhedralDependenceKindV2::Unknown:
    return "Unknown";
  }
  return "Unknown";
}

const char *mlir::streamhls::polyhedral::stringifyDependenceCertainty(
    PolyhedralDependenceCertainty certainty) {
  switch (certainty) {
  case PolyhedralDependenceCertainty::Must:
    return "Must";
  case PolyhedralDependenceCertainty::May:
    return "May";
  case PolyhedralDependenceCertainty::Unknown:
    return "Unknown";
  }
  return "Unknown";
}

const char *mlir::streamhls::polyhedral::stringifyDependenceEvidenceSource(
    PolyhedralDependenceEvidenceSource source) {
  switch (source) {
  case PolyhedralDependenceEvidenceSource::IslFlow:
    return "IslFlow";
  case PolyhedralDependenceEvidenceSource::ScheduleFilteredSameElement:
    return "ScheduleFilteredSameElement";
  case PolyhedralDependenceEvidenceSource::StrictFlowWaw:
    return "StrictFlowWaw";
  case PolyhedralDependenceEvidenceSource::Footprint:
    return "Footprint";
  case PolyhedralDependenceEvidenceSource::LegacyFallback:
    return "LegacyFallback";
  case PolyhedralDependenceEvidenceSource::MemoryReuseHeuristic:
    return "MemoryReuseHeuristic";
  case PolyhedralDependenceEvidenceSource::Unknown:
    return "Unknown";
  }
  return "Unknown";
}

const char *mlir::streamhls::polyhedral::stringifyProofStatusV2(
    PolyhedralProofStatusV2 status) {
  switch (status) {
  case PolyhedralProofStatusV2::Proven:
    return "proven";
  case PolyhedralProofStatusV2::Disproven:
    return "disproven";
  case PolyhedralProofStatusV2::Blocked:
    return "blocked";
  case PolyhedralProofStatusV2::UnknownMissingEvidence:
    return "unknown_missing_evidence";
  case PolyhedralProofStatusV2::UnknownUntrustedSchedule:
    return "unknown_untrusted_schedule";
  case PolyhedralProofStatusV2::UnknownSymbolic:
    return "unknown_symbolic";
  case PolyhedralProofStatusV2::Unsupported:
    return "unsupported";
  case PolyhedralProofStatusV2::ConflictBetweenEvidence:
    return "conflict_between_evidence";
  case PolyhedralProofStatusV2::NotApplicable:
    return "not_applicable";
  }
  return "unknown_missing_evidence";
}

int mlir::streamhls::polyhedral::findScheduleTrustFactId(
    const PolyhedralScop &scop, unsigned srcStmtId, unsigned dstStmtId) {
  for (const PolyhedralScheduleTrustFact &fact : scop.scheduleTrustFacts) {
    if (fact.srcStmtId == srcStmtId && fact.dstStmtId == dstStmtId)
      return static_cast<int>(fact.trustId);
  }
  return -1;
}

void mlir::streamhls::polyhedral::populateDependenceFactTaxonomy(
    PolyhedralDependenceFact &fact, bool experimentalFlow) {
  fact.liveRelationAvailable =
      fact.mapStatus == PolyhedralDependenceFactMapStatus::Available &&
      fact.relationMap.isValid();

  if (fact.provenance.find("schedule_filtered") != std::string::npos ||
      fact.provenance.find("waw") != std::string::npos) {
    fact.dependenceKindV2 =
        stringifyDependenceKindV2(PolyhedralDependenceKindV2::WAWStructural);
    fact.dependenceCertainty =
        stringifyDependenceCertainty(PolyhedralDependenceCertainty::Must);
    fact.dependenceSource = stringifyDependenceEvidenceSource(
        PolyhedralDependenceEvidenceSource::ScheduleFilteredSameElement);
    return;
  }

  switch (fact.kind) {
  case DependenceKind::RAW:
    fact.dependenceKindV2 = stringifyDependenceKindV2(
        experimentalFlow ? PolyhedralDependenceKindV2::RAWMay
                         : PolyhedralDependenceKindV2::RAWMust);
    fact.dependenceCertainty = stringifyDependenceCertainty(
        experimentalFlow ? PolyhedralDependenceCertainty::May
                       : PolyhedralDependenceCertainty::Must);
    fact.dependenceSource = stringifyDependenceEvidenceSource(
        PolyhedralDependenceEvidenceSource::IslFlow);
    break;
  case DependenceKind::WAR:
    fact.dependenceKindV2 = stringifyDependenceKindV2(
        experimentalFlow ? PolyhedralDependenceKindV2::WARMay
                         : PolyhedralDependenceKindV2::WARMust);
    fact.dependenceCertainty = stringifyDependenceCertainty(
        experimentalFlow ? PolyhedralDependenceCertainty::May
                       : PolyhedralDependenceCertainty::Must);
    fact.dependenceSource = stringifyDependenceEvidenceSource(
        PolyhedralDependenceEvidenceSource::IslFlow);
    break;
  case DependenceKind::WAW:
    fact.dependenceKindV2 =
        stringifyDependenceKindV2(PolyhedralDependenceKindV2::WAWStructural);
    fact.dependenceCertainty =
        stringifyDependenceCertainty(PolyhedralDependenceCertainty::Must);
    fact.dependenceSource = stringifyDependenceEvidenceSource(
        PolyhedralDependenceEvidenceSource::ScheduleFilteredSameElement);
    break;
  default:
    fact.dependenceKindV2 =
        stringifyDependenceKindV2(PolyhedralDependenceKindV2::Unknown);
    fact.dependenceCertainty =
        stringifyDependenceCertainty(PolyhedralDependenceCertainty::Unknown);
    fact.dependenceSource = stringifyDependenceEvidenceSource(
        PolyhedralDependenceEvidenceSource::Unknown);
    break;
  }
}

PolyhedralProofStatusV2 mlir::streamhls::polyhedral::proofStatusV2ForWawDiagnostic(
    const PolyhedralWawDiagnostic &diag, const PolyhedralScop &scop) {
  if (diag.status == PolyhedralWawStatus::SuppressedByDisjointFootprint)
    return PolyhedralProofStatusV2::Disproven;
  if (diag.status == PolyhedralWawStatus::Empty)
    return PolyhedralProofStatusV2::Disproven;
  if (diag.status == PolyhedralWawStatus::Exists) {
    if (!isScheduleTreeSemanticsFaithful(scop))
      return PolyhedralProofStatusV2::UnknownUntrustedSchedule;
    if (diag.liveRelationAvailable)
      return PolyhedralProofStatusV2::Proven;
    return PolyhedralProofStatusV2::UnknownMissingEvidence;
  }
  if (!diag.missingEvidence.empty())
    return PolyhedralProofStatusV2::UnknownMissingEvidence;
  return PolyhedralProofStatusV2::UnknownSymbolic;
}

PolyhedralProofStatusV2
mlir::streamhls::polyhedral::proofStatusV2ForFlowWawDiagnostic(
    const PolyhedralFlowWawDiagnostic &diag) {
  switch (diag.status) {
  case PolyhedralFlowWawStatus::Disabled:
    return PolyhedralProofStatusV2::NotApplicable;
  case PolyhedralFlowWawStatus::SkippedUntrustedSchedule:
    return PolyhedralProofStatusV2::UnknownUntrustedSchedule;
  case PolyhedralFlowWawStatus::SkippedComplexityGuard:
    return PolyhedralProofStatusV2::Blocked;
  case PolyhedralFlowWawStatus::ProvenExists:
    if (diag.evidenceConsistency == "conflict_with_structural_waw")
      return PolyhedralProofStatusV2::ConflictBetweenEvidence;
    return PolyhedralProofStatusV2::Proven;
  case PolyhedralFlowWawStatus::ProvenEmpty:
    return PolyhedralProofStatusV2::Disproven;
  case PolyhedralFlowWawStatus::Timeout:
    return PolyhedralProofStatusV2::Blocked;
  case PolyhedralFlowWawStatus::Unsupported:
    return PolyhedralProofStatusV2::Unsupported;
  case PolyhedralFlowWawStatus::Error:
    return PolyhedralProofStatusV2::UnknownMissingEvidence;
  }
  return PolyhedralProofStatusV2::UnknownMissingEvidence;
}

PolyhedralProofStatusV2 mlir::streamhls::polyhedral::proofStatusV2ForDataflowEdge(
    const PolyhedralDataflowEdge &edge, const PolyhedralScop &scop) {
  if (edge.kind == PolyhedralDataflowEdgeKind::MemoryReuse)
    return PolyhedralProofStatusV2::NotApplicable;
  if (edge.dependenceFactId >= 0 && edge.liveRelationAvailable &&
      edge.distanceIsIslBacked)
    return PolyhedralProofStatusV2::Proven;
  if (edge.dependenceFactId >= 0 && edge.liveRelationAvailable)
    return PolyhedralProofStatusV2::Proven;
  if (edge.kind == PolyhedralDataflowEdgeKind::RAW &&
      edge.streamability == PolyhedralStreamability::Streamable &&
      !edge.liveRelationAvailable)
    return PolyhedralProofStatusV2::UnknownMissingEvidence;
  if (!isScheduleTreeSemanticsFaithful(scop) &&
      edge.kind != PolyhedralDataflowEdgeKind::MemoryReuse)
    return PolyhedralProofStatusV2::UnknownUntrustedSchedule;
  if (edge.distanceKind == PolyhedralDistanceKind::Symbolic)
    return PolyhedralProofStatusV2::UnknownSymbolic;
  if (edge.hasUnsupported)
    return PolyhedralProofStatusV2::Blocked;
  return PolyhedralProofStatusV2::UnknownMissingEvidence;
}

static PolyhedralProofStatusV2 proofStatusV2ForReduction(
    const PolyhedralReductionCandidate &candidate) {
  switch (candidate.legalityStatus) {
  case PolyhedralReductionLegalityStatus::Isolatable:
    return PolyhedralProofStatusV2::Proven;
  case PolyhedralReductionLegalityStatus::MaybeIsolatable:
    return PolyhedralProofStatusV2::UnknownSymbolic;
  case PolyhedralReductionLegalityStatus::Blocked:
    return PolyhedralProofStatusV2::Blocked;
  case PolyhedralReductionLegalityStatus::Unknown:
    return PolyhedralProofStatusV2::UnknownMissingEvidence;
  }
  return PolyhedralProofStatusV2::UnknownMissingEvidence;
}

static PolyhedralProofStatusV2 proofStatusV2ForBanking(
    const PolyhedralArrayBankingDiagnostic &diag) {
  switch (diag.status) {
  case PolyhedralBankingLegalityStatus::Bankable:
    return PolyhedralProofStatusV2::Proven;
  case PolyhedralBankingLegalityStatus::MaybeBankable:
    return PolyhedralProofStatusV2::UnknownSymbolic;
  case PolyhedralBankingLegalityStatus::Blocked:
    return PolyhedralProofStatusV2::Blocked;
  case PolyhedralBankingLegalityStatus::Unknown:
    return PolyhedralProofStatusV2::UnknownMissingEvidence;
  }
  return PolyhedralProofStatusV2::UnknownMissingEvidence;
}

void mlir::streamhls::polyhedral::buildScheduleTrustFacts(PolyhedralScop &scop) {
  scop.scheduleTrustFacts.clear();
  scop.scheduleTrustSummary = PolyhedralScheduleTrustSummary{};
  const bool faithful = isScheduleTreeSemanticsFaithful(scop);
  const unsigned stmtCount = scop.statements.size();

  for (unsigned src = 0; src < stmtCount; ++src) {
    for (unsigned dst = 0; dst < stmtCount; ++dst) {
      if (src == dst)
        continue;
      PolyhedralScheduleTrustFact fact;
      fact.trustId = scop.scheduleTrustFacts.size();
      fact.srcStmtId = src;
      fact.dstStmtId = dst;
      fact.scheduleSource = scop.scheduleSource;
      fact.semanticsClass = scop.scheduleSemanticsClass;
      fact.relationAvailable = false;
      if (faithful && scop.derivedScheduleMap.isValid()) {
        fact.trustStatus = "trusted_order_available";
        fact.reason = "global faithful schedule tree semantics";
        ++scop.scheduleTrustSummary.trustedPairCount;
      } else if (!faithful) {
        fact.trustStatus = "untrusted_global_schedule";
        fact.reason =
            "schedule semantics not faithful: " + scop.scheduleSemanticsClass;
        ++scop.scheduleTrustSummary.untrustedPairCount;
      } else {
        fact.trustStatus = "unavailable";
        fact.reason = "faithful schedule semantics but derived map missing";
        ++scop.scheduleTrustSummary.unavailablePairCount;
      }
      scop.scheduleTrustFacts.push_back(std::move(fact));
    }
  }
  scop.scheduleTrustSummary.pairTrustFactCount =
      scop.scheduleTrustFacts.size();
}

void mlir::streamhls::polyhedral::enrichWawDiagnosticEvidence(
    PolyhedralWawDiagnostic &diag, const PolyhedralScop &scop) {
  diag.liveRelationAvailable = diag.relationMap.isValid();
  diag.dependenceKindV2 =
      stringifyDependenceKindV2(PolyhedralDependenceKindV2::WAWStructural);
  diag.dependenceCertainty =
      stringifyDependenceCertainty(PolyhedralDependenceCertainty::Must);
  diag.dependenceSource = stringifyDependenceEvidenceSource(
      PolyhedralDependenceEvidenceSource::ScheduleFilteredSameElement);
  diag.scheduleTrustId =
      findScheduleTrustFactId(scop, diag.srcStmtId, diag.dstStmtId);
  diag.proofStatusV2 =
      stringifyProofStatusV2(proofStatusV2ForWawDiagnostic(diag, scop));
  diag.evidenceRefs.clear();
  if (diag.scheduleTrustId >= 0)
    diag.evidenceRefs.push_back({"schedule_trust",
                                 static_cast<unsigned>(diag.scheduleTrustId)});
}

void mlir::streamhls::polyhedral::enrichFlowWawDiagnosticEvidence(
    PolyhedralFlowWawDiagnostic &diag, const PolyhedralScop &scop) {
  (void)scop;
  diag.liveRelationAvailable = diag.flowDependenceMap.isValid();
  switch (diag.status) {
  case PolyhedralFlowWawStatus::ProvenExists:
  case PolyhedralFlowWawStatus::ProvenEmpty:
    diag.dependenceKindV2 =
        stringifyDependenceKindV2(PolyhedralDependenceKindV2::WAWFlowStrict);
    diag.dependenceCertainty =
        stringifyDependenceCertainty(PolyhedralDependenceCertainty::Must);
    break;
  default:
    diag.dependenceKindV2 =
        stringifyDependenceKindV2(PolyhedralDependenceKindV2::WAWFlowMay);
    diag.dependenceCertainty =
        stringifyDependenceCertainty(PolyhedralDependenceCertainty::May);
    break;
  }
  diag.dependenceSource = stringifyDependenceEvidenceSource(
      PolyhedralDependenceEvidenceSource::StrictFlowWaw);
  diag.proofStatusV2 =
      stringifyProofStatusV2(proofStatusV2ForFlowWawDiagnostic(diag));
  diag.evidenceRefs.clear();
  if (diag.relatedStructuralWawId > 0)
    diag.evidenceRefs.push_back(
        {"waw_diagnostic", diag.relatedStructuralWawId});
}

static unsigned primaryStmtId(const PolyhedralDataflowGraph &graph,
                              unsigned nodeId) {
  const PolyhedralDataflowNode *node = nullptr;
  for (const PolyhedralDataflowNode &n : graph.nodes) {
    if (n.nodeId == nodeId) {
      node = &n;
      break;
    }
  }
  if (!node || node->stmtIds.empty())
    return 0;
  return node->stmtIds.front();
}

void mlir::streamhls::polyhedral::enrichDataflowEdgeEvidence(
    PolyhedralDataflowEdge &edge, const PolyhedralScop &scop) {
  const unsigned srcStmt = primaryStmtId(scop.dataflowGraph, edge.srcNodeId);
  const unsigned dstStmt = primaryStmtId(scop.dataflowGraph, edge.dstNodeId);
  edge.scheduleTrustId = findScheduleTrustFactId(scop, srcStmt, dstStmt);
  edge.liveRelationAvailable = false;
  if (edge.dependenceFactId >= 0 &&
      static_cast<unsigned>(edge.dependenceFactId) <
          scop.dependenceFacts.size()) {
    const PolyhedralDependenceFact &fact =
        scop.dependenceFacts[static_cast<unsigned>(edge.dependenceFactId)];
    edge.liveRelationAvailable = fact.liveRelationAvailable;
  }
  edge.proofStatusV2 =
      stringifyProofStatusV2(proofStatusV2ForDataflowEdge(edge, scop));
  edge.evidenceRefs.clear();
  if (edge.dependenceFactId >= 0)
    edge.evidenceRefs.push_back(
        {"dependence_fact", static_cast<unsigned>(edge.dependenceFactId)});
  if (edge.scheduleTrustId >= 0)
    edge.evidenceRefs.push_back(
        {"schedule_trust", static_cast<unsigned>(edge.scheduleTrustId)});
}

void mlir::streamhls::polyhedral::finalizePolyhedralEvidenceCore(
    PolyhedralScop &scop) {
  for (PolyhedralDependenceFact &fact : scop.dependenceFacts) {
    const bool experimental =
        fact.provenance.find("experimental") != std::string::npos;
    populateDependenceFactTaxonomy(fact, experimental);
  }

  if (scop.scheduleTrustFacts.empty())
    buildScheduleTrustFacts(scop);

  for (PolyhedralWawDiagnostic &diag : scop.wawDiagnostics)
    enrichWawDiagnosticEvidence(diag, scop);
  for (PolyhedralFlowWawDiagnostic &diag : scop.flowWawDiagnostics)
    enrichFlowWawDiagnosticEvidence(diag, scop);

  PolyhedralEvidenceReadiness &readiness = scop.evidenceReadiness;
  readiness = PolyhedralEvidenceReadiness{};
  readiness.coreTextFallbackCount =
      scop.islEvidenceSummary.textReparseFallbackCount;
  readiness.liveEvidenceCoreReady =
      scop.islEvidenceSummary.liveIslDependenceMapCount > 0 &&
      scop.islEvidenceSummary.liveIslScheduleMapAvailable &&
      readiness.coreTextFallbackCount == 0;
  readiness.schedulePairTrustAvailable =
      !scop.scheduleTrustFacts.empty() &&
      scop.scheduleTrustSummary.trustedPairCount > 0;
  readiness.dependenceTaxonomyAvailable = llvm::all_of(
      scop.dependenceFacts,
      [](const PolyhedralDependenceFact &fact) {
        return !fact.dependenceKindV2.empty();
      });

  for (PolyhedralDataflowEdge &edge : scop.dataflowGraph.edges)
    enrichDataflowEdgeEvidence(edge, scop);

  for (const PolyhedralDataflowEdge &edge : scop.dataflowGraph.edges) {
    if (edge.dependenceFactId >= 0)
      ++readiness.pdfgEdgesWithDependenceFactCount;
    if (edge.scheduleTrustId >= 0)
      ++readiness.pdfgEdgesWithScheduleTrustCount;
    if (edge.proofStatusV2 == "conflict_between_evidence")
      ++readiness.proofConflictCount;
  }

  for (PolyhedralReductionCandidate &candidate : scop.reductions) {
    candidate.proofStatusV2 =
        stringifyProofStatusV2(proofStatusV2ForReduction(candidate));
    candidate.evidenceRefs.clear();
    for (unsigned wawId : candidate.relatedWawDiagnosticIds)
      candidate.evidenceRefs.push_back({"waw_diagnostic", wawId});
    for (unsigned factId : candidate.relatedDependenceFactIds)
      candidate.evidenceRefs.push_back({"dependence_fact", factId});
  }

  for (PolyhedralArrayBankingDiagnostic &diag : scop.arrayBankingDiagnostics) {
    diag.proofStatusV2 = stringifyProofStatusV2(proofStatusV2ForBanking(diag));
    diag.evidenceRefs.clear();
    for (unsigned wawId : diag.relatedWawDiagnosticIds)
      diag.evidenceRefs.push_back({"waw_diagnostic", wawId});
    for (unsigned reductionId : diag.relatedReductionIds)
      diag.evidenceRefs.push_back({"reduction", reductionId});
  }

  readiness.readyForPdfgV2 =
      readiness.liveEvidenceCoreReady && readiness.schedulePairTrustAvailable &&
      readiness.dependenceTaxonomyAvailable &&
      readiness.coreTextFallbackCount == 0;

  readiness.readyForSchemaGraph =
      readiness.liveEvidenceCoreReady && readiness.dependenceTaxonomyAvailable;

  unsigned provenRawEdgeCount = 0;
  unsigned liveRelationEdgeCount = 0;
  for (const PolyhedralDataflowEdge &edge : scop.dataflowGraph.edges) {
    if (edge.kind == PolyhedralDataflowEdgeKind::RAW &&
        edge.proofStatusV2 == "proven")
      ++provenRawEdgeCount;
    if (edge.liveRelationAvailable)
      ++liveRelationEdgeCount;
  }
  const bool pairOrderRelationMissing = llvm::all_of(
      scop.scheduleTrustFacts,
      [](const PolyhedralScheduleTrustFact &fact) {
        return !fact.relationAvailable;
      });
  readiness.readyForProducerConsumerProof =
      readiness.readyForSchemaGraph && readiness.schedulePairTrustAvailable &&
      provenRawEdgeCount > 0 && readiness.proofConflictCount == 0;
  if (pairOrderRelationMissing)
    readiness.producerConsumerBlockers.push_back(
        "pair-level ordered schedule relation unavailable");
  if (provenRawEdgeCount == 0)
    readiness.producerConsumerBlockers.push_back(
        "no proven RAW edges with execution-order evidence");
  if (readiness.proofConflictCount > 0)
    readiness.producerConsumerBlockers.push_back(
        "conflicting evidence between modules");

  const bool footprintsAvailable = !scop.accessFootprints.empty();
  const bool bankingAvailable = !scop.arrayBankingDiagnostics.empty();
  readiness.readyForMemoryPlan = readiness.readyForSchemaGraph &&
                                 footprintsAvailable && bankingAvailable;
  if (!footprintsAvailable)
    readiness.memoryPlanBlockers.push_back("access footprints unavailable");
  if (!bankingAvailable)
    readiness.memoryPlanBlockers.push_back(
        "array banking diagnostics unavailable");

  const bool hlsPrepPartialOrBetter =
      scop.hlsPrepPlan.overallReadiness == "ready" ||
      scop.hlsPrepPlan.overallReadiness == "partial";
  const bool experimentalWar = scop.dependences.war.status == "partial" ||
                              scop.dependences.war.status ==
                                  "experimental-unavailable";
  readiness.readyForHlsEmitBridge =
      readiness.readyForProducerConsumerProof && hlsPrepPartialOrBetter &&
      !experimentalWar;
  if (!hlsPrepPartialOrBetter)
    readiness.hlsEmitBlockers.push_back(
        "HLS prep plan not ready/partial: " +
        scop.hlsPrepPlan.overallReadiness);
  if (experimentalWar)
    readiness.hlsEmitBlockers.push_back(
        "experimental WAR dependence diagnostics");

  if (!readiness.liveEvidenceCoreReady)
    readiness.blockingReasons.push_back("live evidence core incomplete");
  if (readiness.coreTextFallbackCount > 0)
    readiness.blockingReasons.push_back("core text reparse fallback remains");
  if (!readiness.schedulePairTrustAvailable)
    readiness.blockingReasons.push_back("schedule pair trust unavailable");
  if (!readiness.dependenceTaxonomyAvailable)
    readiness.blockingReasons.push_back("dependence taxonomy incomplete");
}
