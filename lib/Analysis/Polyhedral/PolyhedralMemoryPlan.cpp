#include "streamhls/Analysis/Polyhedral/PolyhedralMemoryPlan.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccessFootprint.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceFact.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralPartition.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir::streamhls::polyhedral;

namespace {

static void appendUnique(unsigned value, llvm::SmallVectorImpl<unsigned> &out) {
  if (!llvm::is_contained(out, value))
    out.push_back(value);
}

static std::string memrefLabel(int memrefId) {
  if (memrefId < 0)
    return "unknown";
  return "M" + std::to_string(memrefId);
}

static std::string aggregateBankingStatus(
    llvm::ArrayRef<PolyhedralArrayBankingDiagnostic> diagnostics) {
  if (diagnostics.empty())
    return "not_analyzed";
  bool anyBankable = false;
  bool anyMaybe = false;
  bool anyBlocked = false;
  for (const PolyhedralArrayBankingDiagnostic &diag : diagnostics) {
    if (diag.status == PolyhedralBankingLegalityStatus::Bankable)
      anyBankable = true;
    if (diag.status == PolyhedralBankingLegalityStatus::MaybeBankable)
      anyMaybe = true;
    if (diag.status == PolyhedralBankingLegalityStatus::Blocked)
      anyBlocked = true;
  }
  if (anyBlocked)
    return "blocked";
  if (anyBankable)
    return "bankable";
  if (anyMaybe)
    return "maybe_bankable";
  return "not_analyzed";
}

static std::string classifyHazardStatus(bool hasWaw, bool hasWar, bool hasRaw) {
  if (hasWaw && hasWar)
    return "mixed_hazards";
  if (hasWaw)
    return "waw_hazard";
  if (hasWar)
    return "war_hazard";
  if (hasRaw)
    return "raw_only";
  return "no_known_hazard";
}

static std::string classifyMemoryPlanStatus(llvm::StringRef hazardStatus,
                                            llvm::StringRef footprintStatus,
                                            llvm::StringRef bankingStatus) {
  if (hazardStatus == "waw_hazard" || hazardStatus == "mixed_hazards")
    return "blocked_by_hazard";
  if (footprintStatus == "missing_footprints")
    return "unknown_missing_evidence";
  if (bankingStatus == "bankable" && footprintStatus == "footprints_available")
    return "ready_for_memory_planning";
  return "advisory_only";
}

static std::string proofStatusForMemoryPlan(llvm::StringRef memoryPlanStatus) {
  if (memoryPlanStatus == "ready_for_memory_planning")
    return stringifyProofStatusV2(PolyhedralProofStatusV2::UnknownSymbolic);
  if (memoryPlanStatus == "blocked_by_hazard")
    return stringifyProofStatusV2(PolyhedralProofStatusV2::Blocked);
  if (memoryPlanStatus == "unknown_missing_evidence")
    return stringifyProofStatusV2(
        PolyhedralProofStatusV2::UnknownMissingEvidence);
  return stringifyProofStatusV2(PolyhedralProofStatusV2::UnknownSymbolic);
}

} // namespace

void mlir::streamhls::polyhedral::buildMemoryPlans(PolyhedralScop &scop) {
  scop.memoryPlans.clear();
  scop.memoryPlanSummary = PolyhedralMemoryPlanSummary{};

  llvm::DenseSet<unsigned> memrefIds;
  for (const PolyhedralAccess &access : scop.accessInstances)
    memrefIds.insert(access.memrefId);
  for (const PolyhedralAccessFootprint &fp : scop.accessFootprints)
    memrefIds.insert(fp.memrefId);
  for (const PolyhedralArrayBankingDiagnostic &banking :
       scop.arrayBankingDiagnostics) {
    if (banking.memrefId >= 0)
      memrefIds.insert(static_cast<unsigned>(banking.memrefId));
  }

  unsigned nextPlanId = 0;
  for (unsigned memrefId : memrefIds) {
    PolyhedralMemoryPlan plan;
    plan.planId = nextPlanId++;
    plan.memrefId = static_cast<int>(memrefId);
    plan.memrefName = memrefLabel(plan.memrefId);

    bool hasRaw = false;
    bool hasWar = false;
    bool hasWaw = false;

    for (const PolyhedralAccessFootprint &fp : scop.accessFootprints) {
      if (fp.memrefId != memrefId)
        continue;
      appendUnique(fp.footprintId, plan.footprintIds);
    }
    for (const PolyhedralAccess &access : scop.accessInstances) {
      if (access.memrefId != memrefId)
        continue;
      appendUnique(access.accessInstanceId, plan.accessIds);
    }
    for (const PolyhedralDependenceFact &fact : scop.dependenceFacts) {
      bool touches = false;
      for (const PolyhedralAccess &access : scop.accessInstances) {
        if (access.memrefId != memrefId)
          continue;
        if (access.stmtId == fact.srcStmtId ||
            access.stmtId == fact.dstStmtId)
          touches = true;
      }
      if (!touches)
        continue;
      if (fact.kind == DependenceKind::RAW)
        hasRaw = true;
      if (fact.kind == DependenceKind::WAR)
        hasWar = true;
      appendUnique(fact.factId, plan.dependenceFactIds);
    }
    for (const PolyhedralWawDiagnostic &waw : scop.wawDiagnostics) {
      if (waw.memrefId != static_cast<int>(memrefId))
        continue;
      if (waw.status == PolyhedralWawStatus::Exists) {
        hasWaw = true;
        appendUnique(waw.wawId, plan.wawBlockerIds);
      }
    }
    plan.hasWarBlocker = hasWar;
    for (const PolyhedralArrayBankingDiagnostic &banking :
         scop.arrayBankingDiagnostics) {
      if (banking.memrefId != static_cast<int>(memrefId))
        continue;
      appendUnique(banking.bankingId, plan.bankingDiagnosticIds);
    }
    for (const PolyhedralPartitionOpportunity &opp :
         scop.partitionOpportunities) {
      if (!llvm::is_contained(opp.memrefIds, memrefId))
        continue;
      appendUnique(opp.opportunityId, plan.partitionOpportunityIds);
    }
    for (const PolyhedralReductionCandidate &reduction : scop.reductions) {
      if (reduction.memrefId != static_cast<int>(memrefId))
        continue;
      appendUnique(reduction.reductionId, plan.reductionInteractionIds);
    }

    plan.footprintStatus = plan.footprintIds.empty()
                               ? "missing_footprints"
                               : "footprints_available";
    llvm::SmallVector<PolyhedralArrayBankingDiagnostic, 4> bankingForMemref;
    for (const PolyhedralArrayBankingDiagnostic &banking :
         scop.arrayBankingDiagnostics) {
      if (banking.memrefId == static_cast<int>(memrefId))
        bankingForMemref.push_back(banking);
    }
    plan.bankingStatus = aggregateBankingStatus(bankingForMemref);
    plan.partitionStatus = plan.partitionOpportunityIds.empty()
                               ? "no_candidate"
                               : "heuristic_only";
    plan.reuseBufferStatus = "not_analyzed";
    plan.hazardStatus = classifyHazardStatus(hasWaw, hasWar, hasRaw);
    plan.memoryPlanStatus = classifyMemoryPlanStatus(
        plan.hazardStatus, plan.footprintStatus, plan.bankingStatus);
    plan.proofStatusV2 = proofStatusForMemoryPlan(plan.memoryPlanStatus);

    for (unsigned fpId : plan.footprintIds)
      plan.evidenceRefs.push_back({"footprint", fpId});
    for (unsigned bankingId : plan.bankingDiagnosticIds)
      plan.evidenceRefs.push_back({"banking_diagnostic", bankingId});
    for (unsigned wawId : plan.wawBlockerIds)
      plan.evidenceRefs.push_back({"waw_diagnostic", wawId});
    for (unsigned oppId : plan.partitionOpportunityIds)
      plan.evidenceRefs.push_back({"partition_opportunity", oppId});
    for (unsigned reductionId : plan.reductionInteractionIds)
      plan.evidenceRefs.push_back({"reduction", reductionId});

    scop.memoryPlans.push_back(std::move(plan));
  }

  finalizeMemoryPlanSummary(scop);
}

void mlir::streamhls::polyhedral::finalizeMemoryPlanSummary(
    PolyhedralScop &scop) {
  PolyhedralMemoryPlanSummary &summary = scop.memoryPlanSummary;
  summary = PolyhedralMemoryPlanSummary{};
  summary.memoryPlanCount = scop.memoryPlans.size();

  for (const PolyhedralMemoryPlan &plan : scop.memoryPlans) {
    if (plan.footprintStatus == "footprints_available")
      ++summary.plansWithFootprints;
    if (!plan.bankingDiagnosticIds.empty())
      ++summary.plansWithBankingDiagnostics;
    if (!plan.partitionOpportunityIds.empty())
      ++summary.plansWithPartitionCandidates;
    if (!plan.wawBlockerIds.empty() || plan.hasWarBlocker)
      ++summary.plansWithHazardBlockers;
  }

  summary.readyForHlsMemoryPlan = false;
  if (summary.memoryPlanCount == 0)
    summary.blockingReasons.push_back("no memory plans");
  if (summary.plansWithFootprints == 0)
    summary.blockingReasons.push_back("no footprints on memory plans");
  if (summary.plansWithHazardBlockers > 0)
    summary.blockingReasons.push_back("hazard blockers on memory plans");
  summary.blockingReasons.push_back(
      "reuse buffer and emit bridge not implemented");
}
