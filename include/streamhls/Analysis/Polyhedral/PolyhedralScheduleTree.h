#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_SCHEDULE_TREE_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_SCHEDULE_TREE_H

#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"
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

/// Builds original execution isl_schedule tree and derived schedule map on scop.
void buildOriginalIslSchedule(PolyhedralScop &scop, IslCtxOwner &ctxOwner);

#if STREAMHLS_ENABLE_POLYHEDRAL
/// Prefer schedule map from original isl_schedule; fallback to legacy flat union.
/// Caller must isl_union_map_free the result.
isl_union_map *resolveDependenceScheduleMap(const PolyhedralScop &scop,
                                            IslCtxOwner &ctxOwner,
                                            llvm::StringRef &scheduleSourceOut);

/// { [d1]->[d2] : sched(d1) <lex sched(d2) } from a schedule union map.
/// Caller must isl_union_map_free the result.
isl_union_map *buildScheduleLexLtUnionOrder(isl_ctx *ctx,
                                            isl_union_map *scheduleUnion);
#endif

const char *stringifyProducerConsumerOrderClass(llvm::StringRef orderClass);

/// Classify RAW producer-consumer order using schedule-backed evidence.
std::string classifyProducerConsumerOrder(const PolyhedralScop &scop,
                                          unsigned srcStmtId,
                                          unsigned dstStmtId);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_SCHEDULE_TREE_H
