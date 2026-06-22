#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_DUMP_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_DUMP_H

#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace streamhls {
namespace polyhedral {

constexpr unsigned kPolyhedralSidepathJsonSchemaVersion = 1;

void dumpPolyhedralScopHuman(const PolyhedralScop &scop, bool withDfg,
                             bool computeDeps, bool dumpDataflowGraph,
                             bool dumpPartitionOpportunities,
                             bool dumpHlsPrepPlan,
                             llvm::raw_ostream &os);
void dumpPolyhedralScopJson(const PolyhedralScop &scop, bool withDfg,
                            bool computeDeps, bool dumpDataflowGraph,
                            bool dumpPartitionOpportunities,
                            bool dumpHlsPrepPlan,
                            llvm::raw_ostream &os);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_DUMP_H
