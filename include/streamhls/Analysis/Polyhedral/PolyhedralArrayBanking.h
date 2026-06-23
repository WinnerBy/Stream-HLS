#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ARRAY_BANKING_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ARRAY_BANKING_H

#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralPartition.h"

#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralDataflowGraph;
struct PolyhedralScop;

enum class PolyhedralBankingLegalityStatus {
  Bankable,
  MaybeBankable,
  Blocked,
  Unknown,
};

enum class PolyhedralBankingPartitionKind {
  Block,
  Cyclic,
  Complete,
  Unknown,
};

const char *stringifyBankingLegalityStatus(PolyhedralBankingLegalityStatus status);
const char *stringifyBankingPartitionKind(PolyhedralBankingPartitionKind kind);

struct PolyhedralArrayBankingDiagnostic {
  unsigned bankingId = 0;
  int memrefId = -1;

  llvm::SmallVector<unsigned, 16> relatedAccessInstanceIds;
  llvm::SmallVector<unsigned, 16> relatedFootprintIds;
  llvm::SmallVector<unsigned, 8> relatedWawDiagnosticIds;
  llvm::SmallVector<unsigned, 4> relatedReductionIds;

  PolyhedralBankingLegalityStatus status = PolyhedralBankingLegalityStatus::Unknown;
  PolyhedralBankingPartitionKind suggestedKind =
      PolyhedralBankingPartitionKind::Unknown;
  int suggestedDim = -1;

  std::string readConflictClass;
  std::string writeConflictClass;
  std::string footprintClass;
  std::string guardClass;
  std::string wawClass;
  std::string reductionClass;
  std::string blockerClass;
  std::string reason;
  std::string proofStatusV2;
  llvm::SmallVector<PolyhedralEvidenceRef, 4> evidenceRefs;
};

struct PolyhedralArrayBankingSummary {
  unsigned arrayBankingCandidateCount = 0;
  unsigned arrayBankingBankableCount = 0;
  unsigned arrayBankingMaybeCount = 0;
  unsigned arrayBankingBlockedCount = 0;
  unsigned arrayBankingUnknownCount = 0;
  unsigned arrayBankingDimInferredCount = 0;
  unsigned arrayBankingWawBlockerCount = 0;
  unsigned arrayBankingGuardBlockerCount = 0;
  unsigned arrayBankingReductionInteractionCount = 0;
};

llvm::SmallVector<PolyhedralArrayBankingDiagnostic, 8>
detectArrayBankingDiagnostics(const PolyhedralScop &scop,
                              const PolyhedralDataflowGraph &pdfg);

PolyhedralArrayBankingSummary
summarizeArrayBankingDiagnostics(
    llvm::ArrayRef<PolyhedralArrayBankingDiagnostic> diagnostics);

void applyArrayBankingFeatures(PolyhedralDataflowFeatures &features,
                               const PolyhedralArrayBankingSummary &summary);

void applyArrayBankingDseFeatures(PolyhedralDseFeatures &dse,
                                  const PolyhedralArrayBankingSummary &summary);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ARRAY_BANKING_H
