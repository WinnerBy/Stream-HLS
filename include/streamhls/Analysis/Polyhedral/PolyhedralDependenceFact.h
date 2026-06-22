#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_FACT_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_FACT_H

#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"

#include "llvm/ADT/SmallVector.h"

#include <string>

#if STREAMHLS_ENABLE_POLYHEDRAL
struct isl_map;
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

#if STREAMHLS_ENABLE_POLYHEDRAL
/// Owns one ISL map copied into the scop-local context. Move-only RAII.
class OwnedIslMap {
public:
  OwnedIslMap() = default;
  explicit OwnedIslMap(isl_map *map);
  OwnedIslMap(OwnedIslMap &&other) noexcept;
  OwnedIslMap &operator=(OwnedIslMap &&other) noexcept;
  OwnedIslMap(const OwnedIslMap &) = delete;
  OwnedIslMap &operator=(const OwnedIslMap &) = delete;
  ~OwnedIslMap();

  isl_map *get() const { return map; }
  bool isValid() const { return map != nullptr; }

private:
  isl_map *map = nullptr;
};
#else
class OwnedIslMap {
public:
  bool isValid() const { return false; }
};
#endif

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
