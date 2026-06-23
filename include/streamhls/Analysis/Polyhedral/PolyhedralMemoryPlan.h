#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_MEMORY_PLAN_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_MEMORY_PLAN_H

#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"

#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralScop;

struct PolyhedralMemoryPlan {
  unsigned planId = 0;
  int memrefId = -1;
  std::string memrefName;

  llvm::SmallVector<unsigned, 16> footprintIds;
  llvm::SmallVector<unsigned, 16> accessIds;
  llvm::SmallVector<unsigned, 8> dependenceFactIds;
  llvm::SmallVector<unsigned, 8> wawBlockerIds;
  bool hasWarBlocker = false;

  llvm::SmallVector<unsigned, 8> bankingDiagnosticIds;
  llvm::SmallVector<unsigned, 8> partitionOpportunityIds;
  llvm::SmallVector<unsigned, 8> reductionInteractionIds;

  std::string footprintStatus;
  std::string bankingStatus;
  std::string partitionStatus;
  std::string reuseBufferStatus;
  std::string hazardStatus;

  std::string memoryPlanStatus;
  std::string proofStatusV2;

  llvm::SmallVector<PolyhedralEvidenceRef, 8> evidenceRefs;
};

struct PolyhedralMemoryPlanSummary {
  unsigned memoryPlanCount = 0;
  unsigned plansWithFootprints = 0;
  unsigned plansWithBankingDiagnostics = 0;
  unsigned plansWithPartitionCandidates = 0;
  unsigned plansWithHazardBlockers = 0;
  bool readyForHlsMemoryPlan = false;
  llvm::SmallVector<std::string, 8> blockingReasons;
};

void buildMemoryPlans(PolyhedralScop &scop);
void finalizeMemoryPlanSummary(PolyhedralScop &scop);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_MEMORY_PLAN_H
