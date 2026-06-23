#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_EVIDENCE_CORE_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_EVIDENCE_CORE_H

#include "streamhls/Analysis/Polyhedral/IslObjectOwner.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralDependenceFact;
struct PolyhedralScop;
struct PolyhedralWawDiagnostic;
struct PolyhedralFlowWawDiagnostic;
struct PolyhedralDataflowEdge;

enum class PolyhedralDependenceKindV2 {
  RAWMust,
  RAWMay,
  WARMust,
  WARMay,
  WAWStructural,
  WAWFlowStrict,
  WAWFlowMay,
  ReductionCandidate,
  MemoryReuse,
  Unknown,
};

enum class PolyhedralDependenceCertainty {
  Must,
  May,
  Unknown,
};

enum class PolyhedralDependenceEvidenceSource {
  IslFlow,
  ScheduleFilteredSameElement,
  StrictFlowWaw,
  Footprint,
  LegacyFallback,
  MemoryReuseHeuristic,
  Unknown,
};

enum class PolyhedralProofStatusV2 {
  Proven,
  Disproven,
  Blocked,
  UnknownMissingEvidence,
  UnknownUntrustedSchedule,
  UnknownSymbolic,
  Unsupported,
  ConflictBetweenEvidence,
  NotApplicable,
};

const char *stringifyDependenceKindV2(PolyhedralDependenceKindV2 kind);
const char *stringifyDependenceCertainty(PolyhedralDependenceCertainty certainty);
const char *stringifyDependenceEvidenceSource(
    PolyhedralDependenceEvidenceSource source);
const char *stringifyProofStatusV2(PolyhedralProofStatusV2 status);

struct PolyhedralEvidenceRef {
  std::string kind;
  unsigned id = 0;
};

struct PolyhedralScheduleTrustFact {
  unsigned trustId = 0;
  unsigned srcStmtId = 0;
  unsigned dstStmtId = 0;
  std::string trustStatus;
  std::string reason;
  std::string scheduleSource;
  std::string semanticsClass;
  bool relationAvailable = false;
#if STREAMHLS_ENABLE_POLYHEDRAL
  OwnedIslMap orderedRelation;
#endif
};

struct PolyhedralScheduleTrustSummary {
  unsigned pairTrustFactCount = 0;
  unsigned trustedPairCount = 0;
  unsigned untrustedPairCount = 0;
  unsigned unavailablePairCount = 0;
};

struct PolyhedralEvidenceReadiness {
  bool liveEvidenceCoreReady = false;
  bool schedulePairTrustAvailable = false;
  bool dependenceTaxonomyAvailable = false;
  unsigned pdfgEdgesWithDependenceFactCount = 0;
  unsigned pdfgEdgesWithScheduleTrustCount = 0;
  unsigned proofConflictCount = 0;
  unsigned coreTextFallbackCount = 0;
  bool readyForPdfgV2 = false;
  bool readyForSchemaGraph = false;
  bool readyForProducerConsumerProof = false;
  bool readyForMemoryPlan = false;
  bool readyForHlsEmitBridge = false;
  llvm::SmallVector<std::string, 8> blockingReasons;
  llvm::SmallVector<std::string, 8> producerConsumerBlockers;
  llvm::SmallVector<std::string, 8> memoryPlanBlockers;
  llvm::SmallVector<std::string, 8> hlsEmitBlockers;
};

int findScheduleTrustFactId(const PolyhedralScop &scop, unsigned srcStmtId,
                            unsigned dstStmtId);

void populateDependenceFactTaxonomy(PolyhedralDependenceFact &fact,
                                    bool experimentalFlow);

PolyhedralProofStatusV2 proofStatusV2ForWawDiagnostic(
    const PolyhedralWawDiagnostic &diag, const PolyhedralScop &scop);

PolyhedralProofStatusV2 proofStatusV2ForFlowWawDiagnostic(
    const PolyhedralFlowWawDiagnostic &diag);

PolyhedralProofStatusV2 proofStatusV2ForDataflowEdge(
    const PolyhedralDataflowEdge &edge, const PolyhedralScop &scop);

void buildScheduleTrustFacts(PolyhedralScop &scop);
void enrichWawDiagnosticEvidence(PolyhedralWawDiagnostic &diag,
                                 const PolyhedralScop &scop);
void enrichFlowWawDiagnosticEvidence(PolyhedralFlowWawDiagnostic &diag,
                                   const PolyhedralScop &scop);
void enrichDataflowEdgeEvidence(PolyhedralDataflowEdge &edge,
                                const PolyhedralScop &scop);
void finalizePolyhedralEvidenceCore(PolyhedralScop &scop);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_EVIDENCE_CORE_H
