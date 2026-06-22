#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_COVERAGE_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_COVERAGE_H

#include "llvm/ADT/SmallVector.h"

#include <string>
#include <utility>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralCoverage {
  unsigned stmtCount = 0;
  unsigned originalAccessCount = 0;
  unsigned accessInstanceCount = 0;
  unsigned readInstanceCount = 0;
  unsigned writeInstanceCount = 0;
  unsigned convertedReadInstances = 0;
  unsigned convertedWriteInstances = 0;
  unsigned skippedInstances = 0;
  unsigned guardedInstanceCount = 0;
  unsigned symbolicInstanceCount = 0;
  unsigned localUnsupportedCount = 0;
  unsigned sharedOriginalAccessCount = 0;
  unsigned clonedInstanceCount = 0;
  llvm::SmallVector<std::pair<std::string, unsigned>, 8> unsupportedReasonHistogram;
};

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_COVERAGE_H
