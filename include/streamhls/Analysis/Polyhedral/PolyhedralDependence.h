#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralScop;
struct PolyhedralCoverage;
struct PolyhedralDependenceFact;
class IslCtxOwner;

enum class DependenceKind {
  RAW,
  WAR,
  WAW,
  MayRAW,
  MayWAR,
  MayWAW,
  Unknown,
};

enum class DependenceCompleteness {
  Complete,
  Partial,
  Skipped,
  Unavailable,
};

const char *stringifyDependenceKind(DependenceKind kind);
const char *stringifyDependenceCompleteness(DependenceCompleteness completeness);

struct PolyhedralDependenceResult {
  DependenceKind kind = DependenceKind::Unknown;
  DependenceCompleteness completeness = DependenceCompleteness::Unavailable;
  std::string status;
  std::string relationText;
  std::string islRelationText;
  unsigned inputReadEntries = 0;
  unsigned inputWriteEntries = 0;
  unsigned inputScheduleEntries = 0;
  unsigned skippedReadEntries = 0;
  unsigned skippedWriteEntries = 0;
  unsigned skippedScheduleEntries = 0;
  llvm::SmallVector<std::string, 4> warnings;
  llvm::StringMap<unsigned> unsupportedReasonHistogram;
};

struct PolyhedralDependenceCoverage {
  DependenceCompleteness completeness = DependenceCompleteness::Unavailable;
  std::string reason;
  unsigned readInstances = 0;
  unsigned convertedReadInstances = 0;
  unsigned writeInstances = 0;
  unsigned convertedWriteInstances = 0;
  unsigned skippedInstances = 0;
  llvm::SmallVector<std::pair<std::string, unsigned>, 8> unsupportedReasons;
};

struct PolyhedralDependenceDiagnostics {
  bool enabled = false;
  PolyhedralDependenceCoverage coverage;
  PolyhedralDependenceResult raw;
  PolyhedralDependenceResult war;
  PolyhedralDependenceResult waw;
};

PolyhedralDependenceDiagnostics
computeDependenceDiagnostics(const PolyhedralScop &scop, IslCtxOwner &ctxOwner,
                             llvm::SmallVectorImpl<PolyhedralDependenceFact>
                                 *outFacts = nullptr);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_DEPENDENCE_H
