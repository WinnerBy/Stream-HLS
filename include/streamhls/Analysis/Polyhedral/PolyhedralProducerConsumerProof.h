#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_PRODUCER_CONSUMER_PROOF_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_PRODUCER_CONSUMER_PROOF_H

#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralScop;

struct PolyhedralProducerConsumerProof {
  unsigned proofId = 0;
  unsigned producerStmtId = 0;
  unsigned consumerStmtId = 0;
  int memrefId = -1;
  std::string memrefName;

  llvm::SmallVector<unsigned, 8> producerAccessIds;
  llvm::SmallVector<unsigned, 8> consumerAccessIds;

  std::optional<unsigned> dependenceFactId;
  std::optional<unsigned> scheduleTrustId;

  bool dependenceRelationAvailable = false;
  bool scheduleOrderRelationAvailable = false;
  bool orderedDependenceRelationAvailable = false;

#if STREAMHLS_ENABLE_POLYHEDRAL
  OwnedIslMap orderedDependenceRelation;
#endif

  std::string dependenceKindV2;
  std::string dependenceCertainty;
  std::string dependenceSource;

  std::string scheduleOrderStatus;
  std::string producerConsumerStatus;

  std::string distanceClass;
  llvm::SmallVector<int64_t, 4> constantDistance;

  std::string tokenDomainStatus;
  std::string guardAlignmentStatus;
  std::string fifoDepthClass;

  llvm::SmallVector<unsigned, 8> wawBlockerIds;
  bool hasWarBlocker = false;
  llvm::SmallVector<unsigned, 8> reductionInteractionIds;
  llvm::SmallVector<unsigned, 8> bankingRequirementIds;

  std::string proofStatusV2;
  llvm::SmallVector<PolyhedralEvidenceRef, 8> evidenceRefs;
};

struct PolyhedralProducerConsumerSummary {
  unsigned proofCount = 0;
  unsigned orderedDependenceCount = 0;
  unsigned missingPairOrderCount = 0;
  unsigned blockedByWawCount = 0;
  unsigned blockedByWarCount = 0;
  unsigned unknownPredicateCount = 0;
  unsigned constantDistanceCount = 0;
  unsigned symbolicDistanceCount = 0;
  bool readyForPredicateAnalysis = false;
  bool readyForHlsStreamPlan = false;
  llvm::SmallVector<std::string, 8> blockingReasons;
};

void buildProducerConsumerProofs(PolyhedralScop &scop);
void finalizeProducerConsumerSummary(PolyhedralScop &scop);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_PRODUCER_CONSUMER_PROOF_H
