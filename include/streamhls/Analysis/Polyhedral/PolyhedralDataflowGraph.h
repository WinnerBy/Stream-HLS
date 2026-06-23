#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_DATAFLOW_GRAPH_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_DATAFLOW_GRAPH_H

#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceDistance.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralScop;

enum class PolyhedralDataflowEdgeKind {
  RAW,
  WAR,
  WAW,
  MemoryReuse,
  Unknown,
};

enum class PolyhedralStreamability {
  Streamable,
  MaybeStreamable,
  NotStreamable,
  Unknown,
};

enum class PolyhedralEdgeAttributionStatus {
  Exact,
  Ambiguous,
  Unattributed,
  NotApplicable,
};

enum class PolyhedralDistanceKind {
  SameIteration,
  Constant,
  Symbolic,
  Unknown,
  Unavailable,
};

enum class PolyhedralFifoCandidate {
  Yes,
  Maybe,
  No,
  Unknown,
};

const char *stringifyDataflowEdgeKind(PolyhedralDataflowEdgeKind kind);
const char *stringifyStreamability(PolyhedralStreamability streamability);
const char *stringifyEdgeAttributionStatus(PolyhedralEdgeAttributionStatus status);
const char *stringifyDistanceKind(PolyhedralDistanceKind kind);
const char *stringifyFifoCandidate(PolyhedralFifoCandidate candidate);

struct PolyhedralDataflowNode {
  unsigned nodeId = 0;
  llvm::SmallVector<unsigned, 2> stmtIds;
  llvm::SmallVector<unsigned, 4> readMemrefIds;
  llvm::SmallVector<unsigned, 4> writeMemrefIds;
  unsigned loopDepth = 0;
  bool hasGuardedAccess = false;
  bool hasUnconvertedGuardedAccess = false;
  bool hasSymbolicBounds = false;
  bool hasIncompleteCoverage = false;
  bool isReductionCandidate = false;
  std::string reductionKind;
  std::string reductionReason;
  llvm::SmallVector<unsigned, 4> reductionIds;
  std::string domainSummary;
  std::string scheduleSummary;
  std::string opSummary;
};

struct PolyhedralDataflowEdge {
  unsigned edgeId = 0;
  unsigned srcNodeId = 0;
  unsigned dstNodeId = 0;
  int memrefId = -1;
  int dependenceFactId = -1;
  PolyhedralDataflowEdgeKind kind = PolyhedralDataflowEdgeKind::Unknown;
  PolyhedralStreamability streamability = PolyhedralStreamability::Unknown;
  std::string relationText;
  std::string completeness;
  std::string streamabilityReason;
  unsigned producerCount = 0;
  unsigned consumerCount = 0;
  bool requiresBroadcast = false;
  bool hasGuard = false;
  bool hasUnsupported = false;
  std::string estimatedFifoDepth = "unknown";

  llvm::SmallVector<unsigned, 4> attributedMemrefIds;
  llvm::SmallVector<unsigned, 8> producerAccessInstanceIds;
  llvm::SmallVector<unsigned, 8> consumerAccessInstanceIds;
  PolyhedralEdgeAttributionStatus attributionStatus =
      PolyhedralEdgeAttributionStatus::Unattributed;
  std::string attributionReason;

  PolyhedralDistanceKind distanceKind = PolyhedralDistanceKind::Unknown;
  std::string distanceSummary;
  std::string scheduleDeltaSummary;
  std::string distanceSource = "unknown";
  std::string distanceReason;
  llvm::SmallVector<PolyhedralDistanceComponent, 4> distanceComponents;
  bool distanceIsCompleteConstant = false;
  bool distanceHasUnknown = false;
  bool distanceIsIslBacked = false;

  int scheduleTrustId = -1;
  bool liveRelationAvailable = false;
  std::string proofStatusV2;
  llvm::SmallVector<PolyhedralEvidenceRef, 4> evidenceRefs;

  PolyhedralFifoCandidate fifoCandidate = PolyhedralFifoCandidate::Unknown;
  std::string fifoReason;
  std::string fanoutFootprintClass;
  std::string producerConsumerOrderClass;
  std::string scheduleSource;
};

struct PolyhedralDataflowFeatures {
  unsigned nodeCount = 0;
  unsigned edgeCount = 0;
  unsigned rawEdgeCount = 0;
  unsigned warEdgeCount = 0;
  unsigned wawEdgeCount = 0;
  unsigned memoryReuseEdgeCount = 0;
  unsigned streamableEdgeCount = 0;
  unsigned maybeStreamableEdgeCount = 0;
  unsigned nonStreamableEdgeCount = 0;
  unsigned unknownStreamabilityEdgeCount = 0;
  unsigned exactAttributedEdgeCount = 0;
  unsigned ambiguousAttributedEdgeCount = 0;
  unsigned unattributedEdgeCount = 0;
  unsigned fifoCandidateCount = 0;
  unsigned maybeFifoCandidateCount = 0;
  unsigned nonFifoCandidateCount = 0;
  unsigned wawHazardCandidateCount = 0;
  unsigned multiWriterMemrefCount = 0;
  unsigned memrefCount = 0;
  unsigned inputMemrefCount = 0;
  unsigned outputMemrefCount = 0;
  unsigned tempMemrefCount = 0;
  unsigned reductionCandidateCount = 0;
  unsigned readModifyWriteCount = 0;
  unsigned loopCarriedAccumulatorCount = 0;
  unsigned initUpdateFinalCandidateCount = 0;
  unsigned partialSumStreamCandidateCount = 0;
  unsigned privateScalarCandidateCount = 0;
  unsigned unknownReductionCount = 0;
  unsigned guardedNodeCount = 0;
  unsigned symbolicNodeCount = 0;
  unsigned maxLoopDepth = 0;
  bool coverageComplete = false;
  unsigned fanoutEdgeCount = 0;
  unsigned estimatedFifoEdgeCount = 0;
  unsigned islDistanceEdgeCount = 0;
  unsigned islReparsedDistanceEdgeCount = 0;
  unsigned textFallbackDistanceEdgeCount = 0;
  unsigned completeConstantDistanceEdgeCount = 0;
  unsigned unknownDistanceEdgeCount = 0;
  unsigned footprintCount = 0;
  unsigned unavailableFootprintCount = 0;
  unsigned writeFootprintPairCount = 0;
  unsigned writeFootprintDisjointPairCount = 0;
  unsigned writeFootprintOverlapPairCount = 0;
  unsigned writeFootprintUnknownPairCount = 0;
  unsigned wawHazardSuppressedByDisjointFootprintCount = 0;
  unsigned wawHazardKeptByOverlapFootprintCount = 0;
  unsigned equalReadFootprintBroadcastCount = 0;
  unsigned disjointReadFootprintPartitionCandidateCount = 0;
  unsigned overlapReadFootprintFanoutCount = 0;
  unsigned unknownReadFootprintFanoutCount = 0;
  unsigned wawRelationExistsCount = 0;
  unsigned wawRelationEmptyCount = 0;
  unsigned wawRelationUnknownCount = 0;
  unsigned wawScheduleFilteredCount = 0;
  unsigned symbolicDistanceEdgeCount = 0;
  unsigned nestedGuardConvertedCount = 0;
  unsigned symbolGuardConvertedCount = 0;
  unsigned reductionIsolatableCount = 0;
  unsigned reductionMaybeIsolatableCount = 0;
  unsigned reductionBlockedCount = 0;
  unsigned reductionUnknownLegalityCount = 0;
  unsigned reductionWawBlockerCount = 0;
  unsigned reductionSymbolicDistanceCount = 0;
  unsigned reductionGuardedUpdateCount = 0;
  unsigned arrayBankingCandidateCount = 0;
  unsigned arrayBankingBankableCount = 0;
  unsigned arrayBankingMaybeCount = 0;
  unsigned arrayBankingBlockedCount = 0;
  unsigned arrayBankingUnknownCount = 0;
  unsigned arrayBankingDimInferredCount = 0;
  unsigned arrayBankingWawBlockerCount = 0;
  unsigned arrayBankingGuardBlockerCount = 0;
  unsigned arrayBankingReductionInteractionCount = 0;
  llvm::StringMap<unsigned> unsupportedReasonHistogram;
};

struct PolyhedralDataflowGraph {
  bool enabled = false;
  llvm::SmallVector<PolyhedralDataflowNode, 8> nodes;
  llvm::SmallVector<PolyhedralDataflowEdge, 16> edges;
  PolyhedralDataflowFeatures features;
  llvm::SmallVector<std::string, 8> warnings;
};

PolyhedralStreamability
classifyStreamability(const PolyhedralDataflowEdge &edge,
                      const PolyhedralScop &scop,
                      const PolyhedralDataflowGraph &graph);

PolyhedralDataflowGraph
buildPolyhedralDataflowGraph(PolyhedralScop &scop);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_DATAFLOW_GRAPH_H
