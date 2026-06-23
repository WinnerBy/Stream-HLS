#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_FACT_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_FACT_H

#include "streamhls/Analysis/Polyhedral/IslObjectOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"

#include "llvm/ADT/SmallVector.h"

#include <string>

#if STREAMHLS_ENABLE_POLYHEDRAL
struct isl_union_map;
#endif

namespace mlir {
namespace streamhls {
namespace polyhedral {

enum class PolyhedralDependenceFactMapStatus {
  Available,
  Unavailable,
};

const char *stringifyDependenceFactMapStatus(PolyhedralDependenceFactMapStatus status);

struct PolyhedralDependenceFact {
  unsigned factId = 0;
  DependenceKind kind = DependenceKind::Unknown;
  unsigned srcStmtId = 0;
  unsigned dstStmtId = 0;
  DependenceCompleteness completeness = DependenceCompleteness::Unavailable;
  std::string relationText;
  std::string provenance;
  std::string reason;
  PolyhedralDependenceFactMapStatus mapStatus =
      PolyhedralDependenceFactMapStatus::Unavailable;
  std::string dependenceKindV2;
  std::string dependenceCertainty;
  std::string dependenceSource;
  bool liveRelationAvailable = false;
#if STREAMHLS_ENABLE_POLYHEDRAL
  OwnedIslMap relationMap;
#endif
};

#if STREAMHLS_ENABLE_POLYHEDRAL
void buildDependenceFactsFromUnionMap(
    isl_union_map *unionMap, DependenceKind kind,
    DependenceCompleteness completeness, llvm::StringRef provenance,
    llvm::SmallVectorImpl<PolyhedralDependenceFact> &facts,
    unsigned &nextFactId);
#endif

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_FACT_H
