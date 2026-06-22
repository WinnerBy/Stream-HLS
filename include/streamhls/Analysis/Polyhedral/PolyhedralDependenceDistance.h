#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_DISTANCE_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_DISTANCE_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/map.h"
#endif

namespace mlir {
namespace streamhls {
namespace polyhedral {

enum class PolyhedralDistanceSource {
  Isl,
  IslReparsed,
  TextFallback,
  Unavailable,
};

enum class PolyhedralDistanceComponentKind {
  Zero,
  Constant,
  Symbolic,
  Unknown,
};

struct PolyhedralDistanceComponent {
  unsigned dim = 0;
  PolyhedralDistanceComponentKind kind =
      PolyhedralDistanceComponentKind::Unknown;
  int64_t value = 0;
  std::string expression;
  std::string reason;
};

struct PolyhedralDistanceVector {
  PolyhedralDistanceSource source = PolyhedralDistanceSource::Unavailable;
  llvm::SmallVector<PolyhedralDistanceComponent, 4> components;
  bool isCompleteConstant = false;
  bool hasUnknown = false;
  std::string summary;
  std::string reason;
  std::string scheduleDelta;
};

const char *stringifyDistanceSource(PolyhedralDistanceSource source);
const char *stringifyDistanceComponentKind(PolyhedralDistanceComponentKind kind);

inline bool isIslBackedDistanceSource(llvm::StringRef source) {
  return source == "isl" || source == "isl_reparsed";
}

#if STREAMHLS_ENABLE_POLYHEDRAL
/// Compute dependence distance directly from a structured ISL map (no reparse).
PolyhedralDistanceVector computeDependenceDistanceFromMap(isl_map *map);
#endif

/// Compute dependence distance with ISL constraint extraction when enabled,
/// falling back to legacy textual parsing only when ISL parse/extract fails.
PolyhedralDistanceVector
computeDependenceDistanceVector(llvm::StringRef relationText);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_DISTANCE_H
