#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_SCHEDULE_TREE_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_SCHEDULE_TREE_H

#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIslEvidence.h"
#include "streamhls/Analysis/Polyhedral/IslScheduleOwner.h"

#include "llvm/ADT/StringRef.h"

#include <string>

#if STREAMHLS_ENABLE_POLYHEDRAL
struct isl_map;
struct isl_union_map;
#endif

namespace mlir {
namespace streamhls {
namespace polyhedral {

struct PolyhedralScop;

const char *stringifyScheduleSemanticsClass(llvm::StringRef cls);
const char *stringifyScheduleDimensionOrder(llvm::StringRef order);

/// True when schedule-backed dependence/WAW/PDFG proofs may use the tree map.
bool isScheduleTreeSemanticsFaithful(const PolyhedralScop &scop);

/// Builds original execution isl_schedule tree and derived schedule map on scop.
void buildOriginalIslSchedule(PolyhedralScop &scop, IslCtxOwner &ctxOwner);

#if STREAMHLS_ENABLE_POLYHEDRAL
isl_union_map *resolveDependenceScheduleMap(
    const PolyhedralScop &scop, IslCtxOwner &ctxOwner,
    llvm::StringRef &scheduleSourceOut,
    PolyhedralIslEvidenceSummary *evidenceSummary = nullptr);

isl_union_map *buildScheduleLexLtUnionOrder(isl_ctx *ctx,
                                            isl_union_map *scheduleUnion);
#endif

const char *stringifyProducerConsumerOrderClass(llvm::StringRef orderClass);

std::string classifyProducerConsumerOrder(const PolyhedralScop &scop,
                                          unsigned srcStmtId,
                                          unsigned dstStmtId);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_SCHEDULE_TREE_H
