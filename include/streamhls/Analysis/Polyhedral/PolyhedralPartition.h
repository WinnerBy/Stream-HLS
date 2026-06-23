#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_PARTITION_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_PARTITION_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralDataflowGraph;
struct PolyhedralScop;

enum class PolyhedralPartitionRecommendation {
  KeepFused,
  SplitProducerConsumer,
  IsolateReduction,
  BroadcastFanout,
  MemoryBackedEdge,
  AvoidPartition,
  Unknown,
};

enum class PolyhedralPartitionConfidence {
  High,
  Medium,
  Low,
};

const char *stringifyPartitionRecommendation(PolyhedralPartitionRecommendation rec);
const char *stringifyPartitionConfidence(PolyhedralPartitionConfidence conf);

struct PolyhedralPartitionOpportunity {
  unsigned opportunityId = 0;
  PolyhedralPartitionRecommendation recommendation =
      PolyhedralPartitionRecommendation::Unknown;
  PolyhedralPartitionConfidence confidence = PolyhedralPartitionConfidence::Low;

  llvm::SmallVector<unsigned, 4> nodeIds;
  llvm::SmallVector<unsigned, 4> edgeIds;
  llvm::SmallVector<unsigned, 4> memrefIds;
  llvm::SmallVector<unsigned, 4> reductionIds;

  std::string reason;
  std::string evidenceSummary;

  bool dependsOnExperimentalWar = false;
  bool blockedByWawHazard = false;
  bool blockedByUnsupported = false;
  bool coverageComplete = false;
};

struct PolyhedralPartitionOpportunityCounts {
  unsigned splitProducerConsumer = 0;
  unsigned keepFused = 0;
  unsigned isolateReduction = 0;
  unsigned broadcastFanout = 0;
  unsigned memoryBackedEdge = 0;
  unsigned avoidPartition = 0;
  unsigned unknown = 0;
};

struct PolyhedralDseFeatures {
  std::string kernel;
  std::string sourceKind;
  std::string validationMode;
  bool coverageComplete = false;
  unsigned stmtCount = 0;
  unsigned originalAccessCount = 0;
  unsigned accessInstanceCount = 0;
  unsigned nodeCount = 0;
  unsigned edgeCount = 0;
  unsigned exactAttributedEdgeCount = 0;
  unsigned ambiguousAttributedEdgeCount = 0;
  unsigned unattributedEdgeCount = 0;
  unsigned fifoCandidateCount = 0;
  unsigned maybeFifoCandidateCount = 0;
  unsigned nonFifoCandidateCount = 0;
  unsigned reductionCandidateCount = 0;
  unsigned readModifyWriteCount = 0;
  unsigned loopCarriedAccumulatorCount = 0;
  unsigned partialSumStreamCandidateCount = 0;
  unsigned fanoutEdgeCount = 0;
  unsigned wawHazardCandidateCount = 0;
  unsigned islDistanceEdgeCount = 0;
  unsigned textFallbackDistanceEdgeCount = 0;
  unsigned completeConstantDistanceEdgeCount = 0;
  unsigned unknownDistanceEdgeCount = 0;
  unsigned footprintCount = 0;
  unsigned writeFootprintDisjointPairCount = 0;
  unsigned writeFootprintOverlapPairCount = 0;
  unsigned wawHazardSuppressedByDisjointFootprintCount = 0;
  unsigned equalReadFootprintBroadcastCount = 0;
  unsigned disjointReadFootprintPartitionCandidateCount = 0;
  unsigned arrayBankingCandidateCount = 0;
  unsigned arrayBankingBankableCount = 0;
  unsigned arrayBankingMaybeCount = 0;
  unsigned arrayBankingBlockedCount = 0;
  unsigned arrayBankingUnknownCount = 0;
  unsigned arrayBankingDimInferredCount = 0;
  unsigned arrayBankingWawBlockerCount = 0;
  unsigned arrayBankingGuardBlockerCount = 0;
  unsigned arrayBankingReductionInteractionCount = 0;
  PolyhedralPartitionOpportunityCounts partitionOpportunities;
  llvm::StringMap<unsigned> unsupportedReasonHistogram;
};

llvm::SmallVector<PolyhedralPartitionOpportunity, 16>
detectPolyhedralPartitionOpportunities(const PolyhedralScop &scop,
                                       const PolyhedralDataflowGraph &pdfg);

PolyhedralDseFeatures
computePolyhedralDseFeatures(const PolyhedralScop &scop,
                             llvm::ArrayRef<PolyhedralPartitionOpportunity> opportunities);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_PARTITION_H
