#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_HLS_PREP_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_HLS_PREP_H

#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralScop;

enum class PolyhedralHlsPrepOutputKind {
  AnnotationOnly,
  JsonSidecar,
  PreparedMlir,
  IndependentFlowCandidate,
};

enum class PolyhedralHlsPrepReadiness {
  Ready,
  Partial,
  Experimental,
  NotReady,
};

const char *stringifyHlsPrepOutputKind(PolyhedralHlsPrepOutputKind kind);
const char *stringifyHlsPrepReadiness(PolyhedralHlsPrepReadiness readiness);

struct PolyhedralHlsPrepHint {
  unsigned hintId = 0;
  std::string kind;
  llvm::SmallVector<unsigned, 4> nodeIds;
  llvm::SmallVector<unsigned, 4> edgeIds;
  llvm::SmallVector<unsigned, 4> memrefIds;
  llvm::SmallVector<unsigned, 4> reductionIds;
  std::string recommendation;
  std::string readiness;
  std::string confidence;
  std::string reason;
};

struct PolyhedralHlsPrepPlan {
  llvm::SmallVector<PolyhedralHlsPrepHint, 16> hints;
  llvm::SmallVector<std::string, 4> recommendedOutputs;
  std::string overallReadiness = "not_ready";
  std::string strategySummary;
};

PolyhedralHlsPrepPlan buildPolyhedralHlsPrepPlan(const PolyhedralScop &scop);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_HLS_PREP_H
