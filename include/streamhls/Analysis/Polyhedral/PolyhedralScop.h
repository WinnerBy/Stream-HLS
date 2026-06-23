#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_SCOP_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_SCOP_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccessFootprint.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralCoverage.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceFact.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralHlsPrep.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIslEvidence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralPartition.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"
#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"
#include "streamhls/Analysis/Polyhedral/IslScheduleOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralFlowWawDiagnostics.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralMemoryPlan.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralProducerConsumerProof.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"
#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralScop {
  IslCtxOwner islCtxOwner;
  func::FuncOp func;
  std::string functionName;
  std::string stageName;
  std::string groupingMode;
  std::string sourceKind;
  std::string prepPipeline;
  unsigned prepPassCount = 0;
  std::string validationMode;
  unsigned affineForCount = 0;
  unsigned affineLoadCount = 0;
  unsigned affineStoreCount = 0;
  unsigned writeRootedStmtCount = 0;
  unsigned affineBlockStmtCount = 0;
  unsigned accessCentricStmtCount = 0;
  llvm::SmallVector<Value, 8> memrefs;
  llvm::SmallVector<PolyhedralStmt, 8> statements;
  llvm::SmallVector<PolyhedralOriginalAccess, 16> originalAccesses;
  llvm::SmallVector<PolyhedralAccess, 16> accessInstances;
  llvm::SmallVector<std::string, 4> sharedLoadDiagnostics;
  llvm::SmallVector<std::string, 8> scopSymbolNames;
  PolyhedralCoverage coverage;
  PolyhedralDependenceDiagnostics dependences;
  llvm::SmallVector<PolyhedralDependenceFact, 16> dependenceFacts;
  llvm::SmallVector<PolyhedralAccessFootprint, 16> accessFootprints;
  llvm::SmallVector<PolyhedralFootprintOverlap, 32> footprintOverlaps;
  PolyhedralFootprintDiagnostics footprintDiagnostics;
  PolyhedralDataflowGraph dataflowGraph;
  llvm::SmallVector<PolyhedralReductionCandidate, 8> reductions;
  PolyhedralReductionLegalitySummary reductionLegalitySummary;
  llvm::SmallVector<PolyhedralArrayBankingDiagnostic, 8> arrayBankingDiagnostics;
  PolyhedralArrayBankingSummary arrayBankingSummary;
  llvm::SmallVector<PolyhedralPartitionOpportunity, 16> partitionOpportunities;
  PolyhedralDseFeatures dseFeatures;
  PolyhedralHlsPrepPlan hlsPrepPlan;
  llvm::SmallVector<PolyhedralWawDiagnostic, 32> wawDiagnostics;
  PolyhedralWawDiagnosticsSummary wawDiagnosticsSummary;
  llvm::SmallVector<PolyhedralFlowWawDiagnostic, 32> flowWawDiagnostics;
  PolyhedralFlowWawSummary flowWawSummary;
  PolyhedralIslEvidenceSummary islEvidenceSummary;
  llvm::SmallVector<PolyhedralScheduleTrustFact, 64> scheduleTrustFacts;
  PolyhedralScheduleTrustSummary scheduleTrustSummary;
  PolyhedralEvidenceReadiness evidenceReadiness;
  llvm::SmallVector<PolyhedralProducerConsumerProof, 16> producerConsumerProofs;
  PolyhedralProducerConsumerSummary producerConsumerSummary;
  llvm::SmallVector<PolyhedralMemoryPlan, 8> memoryPlans;
  PolyhedralMemoryPlanSummary memoryPlanSummary;

  std::string unionDomainText;
  std::string readUnionMapText;
  std::string writeUnionMapText;
  std::string scheduleUnionMapText;
  std::string islUnionDomainText;
  std::string islReadUnionMapText;
  std::string islWriteUnionMapText;
  std::string islScheduleUnionMapText;

  OwnedIslUnionMap islReadUnionMap;
  OwnedIslUnionMap islWriteUnionMap;

  OwnedIslSchedule originalSchedule;
  OwnedIslUnionMap derivedScheduleMap;
  std::string originalScheduleText;
  std::string originalScheduleStatus = "unavailable";
  std::string originalScheduleReason;
  std::string scheduleSource = "unavailable";
  std::string derivedScheduleMapText;
  std::string scheduleSemanticsClass = "unavailable";
  std::string scheduleDimensionOrder = "unknown";
  bool scheduleFalseOrderGuard = false;
  bool flowBasedWawEnabled = false;
  std::string flowBasedWawStatus = "disabled";

  bool symbolsSupported = true;
  bool localsSupported = false;
  bool relationInequalitiesSupported = true;
  bool guardedAccessSupported = false;
  unsigned guardToDomainConvertedCount = 0;
  unsigned guardToDomainFailedCount = 0;
  std::string unionKind = "isl_union";
  std::string ctxMode = "scop-local";
  std::string flowSmokeStatus = "skipped";

  unsigned islUnionDomainEntries = 0;
  unsigned islUnionReadEntries = 0;
  unsigned islUnionWriteEntries = 0;
  unsigned islUnionScheduleEntries = 0;
  unsigned islUnionSkipped = 0;
  llvm::SmallVector<std::string, 8> islUnionSkippedReasons;
};

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_SCOP_H
