#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_BUILD_OPTIONS_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_BUILD_OPTIONS_H

#include "llvm/ADT/StringRef.h"

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralBuildOptions {
  std::string stageName = "unspecified";
  std::string sourceKind = "unspecified";
  std::string prepPipeline;
  unsigned prepPassCount = 0;
  std::string validationMode = "explicit-dump";
  bool computeFlowSmoke = false;
  bool enableFlowWaw = false;
  bool dumpDataflowGraph = false;
  bool dumpPartitionOpportunities = false;
  bool dumpHlsPrepPlan = false;
};

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_BUILD_OPTIONS_H
