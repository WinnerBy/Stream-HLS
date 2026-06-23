#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_REDUCTION_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_REDUCTION_H

#include "llvm/ADT/SmallVector.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralDataflowGraph;
struct PolyhedralScop;

enum class PolyhedralReductionKind {
  NotReduction,
  SameMemrefReadWrite,
  ReadModifyWrite,
  LoopCarriedAccumulator,
  InitUpdateFinalCandidate,
  PrivateScalarCandidate,
  PartialSumStreamCandidate,
  UnknownReduction,
};

enum class PolyhedralReductionCompleteness {
  Complete,
  Partial,
  Experimental,
  Unavailable,
};

enum class PolyhedralAccumulatorOpKind {
  Add,
  Mul,
  MulAdd,
  Sub,
  Min,
  Max,
  Unknown,
};

enum class PolyhedralReductionLegalityStatus {
  Isolatable,
  MaybeIsolatable,
  Blocked,
  Unknown,
};

const char *stringifyReductionKind(PolyhedralReductionKind kind);
const char *stringifyReductionCompleteness(PolyhedralReductionCompleteness completeness);
const char *stringifyAccumulatorOpKind(PolyhedralAccumulatorOpKind opKind);
const char *stringifyReductionLegalityStatus(PolyhedralReductionLegalityStatus status);

struct PolyhedralReductionCandidate {
  unsigned reductionId = 0;
  unsigned nodeId = 0;
  llvm::SmallVector<unsigned, 2> stmtIds;
  int memrefId = -1;

  llvm::SmallVector<unsigned, 8> readAccessInstanceIds;
  llvm::SmallVector<unsigned, 8> writeAccessInstanceIds;

  PolyhedralReductionKind kind = PolyhedralReductionKind::NotReduction;
  PolyhedralReductionCompleteness completeness =
      PolyhedralReductionCompleteness::Unavailable;
  PolyhedralAccumulatorOpKind opKind = PolyhedralAccumulatorOpKind::Unknown;

  std::string dependenceSummary;
  std::string distanceSummary;
  std::string updateOpSummary;
  std::string initSummary;
  std::string finalWriteSummary;
  std::string reason;

  bool hasGuardedFinalWrite = false;
  bool hasWawHazard = false;
  bool hasWarHazard = false;
  bool hasUnsupported = false;

  PolyhedralReductionLegalityStatus legalityStatus =
      PolyhedralReductionLegalityStatus::Unknown;
  std::string blockerClass;
  std::string accumulatorFootprintClass;
  std::string loopCarriedDistanceClass;
  std::string guardClass;
  unsigned wawBlockerCount = 0;
  llvm::SmallVector<unsigned, 8> relatedWawDiagnosticIds;
  llvm::SmallVector<unsigned, 8> relatedDependenceFactIds;
  llvm::SmallVector<unsigned, 8> initAccessInstanceIds;
  llvm::SmallVector<unsigned, 8> updateAccessInstanceIds;
  llvm::SmallVector<unsigned, 8> finalWriteAccessInstanceIds;
  std::string legalityReason;
  std::string proofStatusV2;
  llvm::SmallVector<PolyhedralEvidenceRef, 4> evidenceRefs;
};

struct PolyhedralReductionLegalitySummary {
  unsigned reductionIsolatableCount = 0;
  unsigned reductionMaybeIsolatableCount = 0;
  unsigned reductionBlockedCount = 0;
  unsigned reductionUnknownCount = 0;
  unsigned reductionWawBlockerCount = 0;
  unsigned reductionSymbolicDistanceCount = 0;
  unsigned reductionGuardedUpdateCount = 0;
  unsigned reductionWawResolvedByOriginalScheduleCount = 0;
};

llvm::SmallVector<PolyhedralReductionCandidate, 8>
detectPolyhedralReductions(const PolyhedralScop &scop,
                           const PolyhedralDataflowGraph &pdfg);

void applyReductionDiagnostics(PolyhedralScop &scop,
                               PolyhedralDataflowGraph &pdfg);

void classifyReductionLegality(PolyhedralReductionCandidate &candidate,
                               const PolyhedralScop &scop,
                               const PolyhedralDataflowGraph &pdfg);

PolyhedralReductionLegalitySummary
summarizeReductionLegality(llvm::ArrayRef<PolyhedralReductionCandidate> reductions);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_REDUCTION_H
