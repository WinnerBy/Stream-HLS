#include "streamhls/Analysis/Polyhedral/PolyhedralScheduleTree.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/aff.h"
#include "isl/local_space.h"
#include "isl/map.h"
#include "isl/multi.h"
#include "isl/schedule.h"
#include "isl/set.h"
#include "isl/space.h"
#include "isl/union_map.h"
#include "isl/union_set.h"
#include "isl/val.h"
#endif

using namespace mlir::streamhls::polyhedral;

namespace {

static bool isAvailableText(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static std::string islObjectToCString(char *cstr) {
  if (!cstr)
    return unavailableIslText("isl_to_str failed");
  std::string result = cstr;
  free(cstr);
  return result;
}

} // namespace

const char *mlir::streamhls::polyhedral::stringifyScheduleSemanticsClass(
    llvm::StringRef cls) {
  if (cls == "faithful_simple_loop_nest")
    return "faithful_simple_loop_nest";
  if (cls == "partial_mixed_depth")
    return "partial_mixed_depth";
  if (cls == "unsupported_rank_mismatch")
    return "unsupported_rank_mismatch";
  if (cls == "unsupported_local_dims")
    return "unsupported_local_dims";
  if (cls == "unsupported_mixed_depth_schedule")
    return "unsupported_mixed_depth_schedule";
  return "unavailable";
}

const char *mlir::streamhls::polyhedral::stringifyScheduleDimensionOrder(
    llvm::StringRef order) {
  if (order == "loop_dims_then_stmt_order")
    return "loop_dims_then_stmt_order";
  if (order == "stmt_block_then_loop_dims")
    return "stmt_block_then_loop_dims";
  return "unknown";
}

bool mlir::streamhls::polyhedral::isScheduleTreeSemanticsFaithful(
    const PolyhedralScop &scop) {
  return scop.scheduleSemanticsClass == "faithful_simple_loop_nest" &&
         scop.originalScheduleStatus == "available" && !scop.scheduleFalseOrderGuard;
}

#if STREAMHLS_ENABLE_POLYHEDRAL

OwnedIslSchedule::OwnedIslSchedule(isl_schedule *schedule) : schedule(schedule) {}

OwnedIslSchedule::OwnedIslSchedule(OwnedIslSchedule &&other) noexcept
    : schedule(other.schedule) {
  other.schedule = nullptr;
}

OwnedIslSchedule &OwnedIslSchedule::operator=(OwnedIslSchedule &&other) noexcept {
  if (this != &other) {
    if (schedule)
      isl_schedule_free(schedule);
    schedule = other.schedule;
    other.schedule = nullptr;
  }
  return *this;
}

OwnedIslSchedule::~OwnedIslSchedule() {
  if (schedule)
    isl_schedule_free(schedule);
}

isl_schedule *OwnedIslSchedule::copy() const {
  return schedule ? isl_schedule_copy(schedule) : nullptr;
}

std::string OwnedIslSchedule::toString() const {
  if (!schedule)
    return unavailableIslText("null schedule");
  return islObjectToCString(isl_schedule_to_str(schedule));
}

namespace {

static mlir::Operation *innermostLoopOp(const PolyhedralStmt &stmt) {
  if (stmt.loopBand.empty())
    return nullptr;
  mlir::Operation *loop = stmt.loopBand.back();
  return loop;
}

static bool sameLoopBand(const PolyhedralStmt &a, const PolyhedralStmt &b) {
  if (a.loopBand.size() != b.loopBand.size())
    return false;
  for (unsigned i = 0, e = a.loopBand.size(); i < e; ++i) {
    mlir::Operation *aLoop = a.loopBand[i];
    mlir::Operation *bLoop = b.loopBand[i];
    if (aLoop != bLoop)
      return false;
  }
  return true;
}

static bool detectMixedDepthInterleaving(
    llvm::ArrayRef<const PolyhedralStmt *> ordered) {
  bool sawIncrease = false;
  unsigned lastDepth = static_cast<unsigned>(-1);
  for (const PolyhedralStmt *stmt : ordered) {
    unsigned depth = stmt->loopBand.size();
    if (lastDepth != static_cast<unsigned>(-1) && depth < lastDepth && sawIncrease)
      return true;
    if (lastDepth != static_cast<unsigned>(-1) && depth > lastDepth)
      sawIncrease = true;
    lastDepth = depth;
  }
  return false;
}

static isl_set *readIslSet(isl_ctx *ctx, llvm::StringRef text) {
  if (!isAvailableText(text))
    return nullptr;
  return isl_set_read_from_str(ctx, text.str().c_str());
}

static bool domainHasUnsupportedLocals(isl_set *set) {
  if (!set)
    return true;
  return isl_set_dim(set, isl_dim_div) > 0;
}

static isl_multi_union_pw_aff *mapToDimension(isl_union_set *uset, unsigned depth) {
  if (!uset || isl_union_set_is_empty(uset))
    return nullptr;

  unsigned n = depth + 1;
  isl_union_pw_multi_aff *res =
      isl_union_pw_multi_aff_empty(isl_union_set_get_space(uset));
  isl_set_list *bsetlist = isl_union_set_get_set_list(uset);
  const unsigned nSets = static_cast<unsigned>(isl_set_list_size(bsetlist));
  for (unsigned i = 0; i < nSets; ++i) {
    isl_set *set = isl_set_list_get_at(bsetlist, i);
    unsigned dim = static_cast<unsigned>(isl_set_dim(set, isl_dim_set));
    if (dim < n) {
      isl_set_free(set);
      isl_set_list_free(bsetlist);
      isl_union_pw_multi_aff_free(res);
      isl_union_set_free(uset);
      return nullptr;
    }
    isl_pw_multi_aff *pma = isl_pw_multi_aff_project_out_map(
        isl_set_get_space(set), isl_dim_set, n, dim - n);
    isl_set_free(set);
    if (n > 1)
      pma = isl_pw_multi_aff_drop_dims(pma, isl_dim_out, 0, n - 1);
    res = isl_union_pw_multi_aff_add_pw_multi_aff(res, pma);
  }
  isl_set_list_free(bsetlist);
  isl_union_set_free(uset);
  return isl_multi_union_pw_aff_from_union_pw_multi_aff(res);
}

static isl_schedule *wrapLoopBands(isl_schedule *child, unsigned nDim,
                                   std::string &error) {
  for (int dim = static_cast<int>(nDim) - 1; dim >= 0; --dim) {
    isl_union_set *domain = isl_schedule_get_domain(child);
    if (!domain) {
      error = "isl_schedule_get_domain failed";
      isl_schedule_free(child);
      return nullptr;
    }
    isl_multi_union_pw_aff *mupa = mapToDimension(domain, static_cast<unsigned>(dim));
    if (!mupa) {
      error = "failed to build loop band partial schedule";
      isl_schedule_free(child);
      return nullptr;
    }
    child = isl_schedule_insert_partial_schedule(child, mupa);
    if (!child) {
      error = "isl_schedule_insert_partial_schedule failed";
      return nullptr;
    }
  }
  return child;
}

static isl_schedule *buildStmtLeaf(isl_ctx *ctx, const PolyhedralStmt &stmt,
                                   std::string &error) {
  isl_set *domain = readIslSet(ctx, stmt.islDomainText);
  if (!domain) {
    error = "failed to parse statement ISL domain";
    return nullptr;
  }
  if (domainHasUnsupportedLocals(domain)) {
    isl_set_free(domain);
    error = "unsupported_local_dims";
    return nullptr;
  }
  unsigned nDim = isl_set_dim(domain, isl_dim_set);
  if (!stmt.loopBand.empty() && nDim != stmt.loopBand.size()) {
    isl_set_free(domain);
    error = "unsupported_rank_mismatch";
    return nullptr;
  }
  isl_union_set *ust = isl_union_set_from_set(domain);
  isl_schedule *leaf = isl_schedule_from_domain(ust);
  if (!leaf) {
    error = "isl_schedule_from_domain failed";
    return nullptr;
  }
  return leaf;
}

static isl_schedule *buildInterleavedGroupSchedule(
    isl_ctx *ctx, llvm::ArrayRef<const PolyhedralStmt *> stmts,
    std::string &error) {
  if (stmts.empty()) {
    error = "empty interleaved group";
    return nullptr;
  }
  unsigned nDim = stmts.front()->loopBand.size();
  for (const PolyhedralStmt *stmt : stmts) {
    if (!sameLoopBand(*stmts.front(), *stmt)) {
      error = "unsupported_mixed_depth_schedule";
      return nullptr;
    }
    if (stmt->loopBand.size() != nDim) {
      error = "unsupported_mixed_depth_schedule";
      return nullptr;
    }
  }

  isl_schedule *seq = nullptr;
  for (const PolyhedralStmt *stmt : stmts) {
    isl_schedule *leaf = buildStmtLeaf(ctx, *stmt, error);
    if (!leaf) {
      if (seq)
        isl_schedule_free(seq);
      return nullptr;
    }
    seq = seq ? isl_schedule_sequence(seq, leaf) : leaf;
  }

  return wrapLoopBands(seq, nDim, error);
}

static isl_multi_union_pw_aff *mapToBlockThenLoops(isl_union_set *uset,
                                                   unsigned blockOrder,
                                                   unsigned nLoopDim) {
  if (!uset || isl_union_set_is_empty(uset))
    return nullptr;

  isl_ctx *ctx = isl_union_set_get_ctx(uset);
  isl_union_pw_multi_aff *res =
      isl_union_pw_multi_aff_empty(isl_union_set_get_space(uset));
  isl_set_list *bsetlist = isl_union_set_get_set_list(uset);
  const unsigned nSets = static_cast<unsigned>(isl_set_list_size(bsetlist));
  const unsigned outDims = nLoopDim + 1;
  for (unsigned i = 0; i < nSets; ++i) {
    isl_set *set = isl_set_list_get_at(bsetlist, i);
    unsigned dim = static_cast<unsigned>(isl_set_dim(set, isl_dim_set));
    if (dim < nLoopDim) {
      isl_set_free(set);
      isl_set_list_free(bsetlist);
      isl_union_pw_multi_aff_free(res);
      isl_union_set_free(uset);
      return nullptr;
    }
    isl_space *domSpace = isl_set_get_space(set);
    isl_space *outSpace = isl_space_set_alloc(ctx, 0, outDims);
    isl_space *mapSpace = isl_space_map_from_domain_and_range(
        isl_space_copy(domSpace), outSpace);
    isl_local_space *ls =
        isl_local_space_from_space(isl_space_domain(isl_space_copy(mapSpace)));
    isl_pw_aff_list *affs = isl_pw_aff_list_alloc(ctx, outDims);
    isl_aff *blockAff = isl_aff_val_on_domain(
        isl_local_space_copy(ls),
        isl_val_int_from_si(ctx, static_cast<int>(blockOrder)));
    affs = isl_pw_aff_list_add(affs, isl_pw_aff_from_aff(blockAff));
    for (unsigned d = 0; d < nLoopDim; ++d) {
      isl_pw_aff *var =
          isl_pw_aff_var_on_domain(isl_local_space_copy(ls), isl_dim_set, d);
      affs = isl_pw_aff_list_add(affs, var);
    }
    isl_local_space_free(ls);
    isl_multi_pw_aff *mpa = isl_multi_pw_aff_from_pw_aff_list(mapSpace, affs);
    isl_pw_multi_aff *pma = isl_pw_multi_aff_from_multi_pw_aff(mpa);
    isl_set_free(set);
    res = isl_union_pw_multi_aff_add_pw_multi_aff(res, pma);
  }
  isl_set_list_free(bsetlist);
  isl_union_set_free(uset);
  return isl_multi_union_pw_aff_from_union_pw_multi_aff(res);
}

static isl_schedule *buildSequentialStmtSchedule(isl_ctx *ctx,
                                                 const PolyhedralStmt &stmt,
                                                 unsigned blockOrder,
                                                 std::string &error) {
  isl_schedule *leaf = buildStmtLeaf(ctx, stmt, error);
  if (!leaf)
    return nullptr;

  unsigned nDim = stmt.loopBand.size();
  isl_union_set *domain = isl_schedule_get_domain(leaf);
  if (!domain) {
    error = "isl_schedule_get_domain failed";
    isl_schedule_free(leaf);
    return nullptr;
  }
  isl_multi_union_pw_aff *mupa = mapToBlockThenLoops(domain, blockOrder, nDim);
  if (!mupa) {
    error = "failed to build block-then-loop partial schedule";
    isl_schedule_free(leaf);
    return nullptr;
  }
  isl_schedule *result = isl_schedule_insert_partial_schedule(leaf, mupa);
  if (!result)
    error = "isl_schedule_insert_partial_schedule failed";
  return result;
}

struct StmtRun {
  mlir::Operation *innermostLoop = nullptr;
  llvm::SmallVector<const PolyhedralStmt *, 4> stmts;
};

static llvm::SmallVector<StmtRun, 4>
groupStatementsIntoRuns(llvm::ArrayRef<const PolyhedralStmt *> ordered) {
  llvm::SmallVector<StmtRun, 4> runs;
  for (const PolyhedralStmt *stmt : ordered) {
    mlir::Operation *loop = innermostLoopOp(*stmt);
    if (runs.empty() || runs.back().innermostLoop != loop) {
      StmtRun run;
      run.innermostLoop = loop;
      run.stmts.push_back(stmt);
      runs.push_back(run);
    } else {
      runs.back().stmts.push_back(stmt);
    }
  }
  return runs;
}

static isl_schedule *buildSequentialUnionSchedule(
    isl_ctx *ctx, llvm::ArrayRef<StmtRun> runs, std::string &error) {
  isl_union_map *unionMap = nullptr;
  unsigned blockOrder = 0;
  for (const StmtRun &run : runs) {
    if (run.stmts.size() != 1) {
      error = "expected single-statement sequential runs";
      if (unionMap)
        isl_union_map_free(unionMap);
      return nullptr;
    }
    const PolyhedralStmt &stmt = *run.stmts[0];
    isl_schedule *leaf = buildStmtLeaf(ctx, stmt, error);
    if (!leaf) {
      if (unionMap)
        isl_union_map_free(unionMap);
      return nullptr;
    }
    isl_union_set *domain = isl_schedule_get_domain(leaf);
    isl_schedule_free(leaf);
    if (!domain) {
      error = "isl_schedule_get_domain failed";
      if (unionMap)
        isl_union_map_free(unionMap);
      return nullptr;
    }
    isl_multi_union_pw_aff *mupa =
        mapToBlockThenLoops(domain, blockOrder, stmt.loopBand.size());
    ++blockOrder;
    if (!mupa) {
      error = "failed to build block-then-loop partial schedule";
      if (unionMap)
        isl_union_map_free(unionMap);
      return nullptr;
    }
    isl_union_map *stmtMap = isl_union_map_from_multi_union_pw_aff(mupa);
    unionMap =
        unionMap ? isl_union_map_union(unionMap, stmtMap) : stmtMap;
  }

  if (!unionMap) {
    error = "empty sequential schedule union map";
    return nullptr;
  }

  isl_union_set *domain = isl_union_map_domain(isl_union_map_copy(unionMap));
  isl_schedule *sched = isl_schedule_from_domain(domain);
  if (!sched) {
    error = "isl_schedule_from_domain failed";
    isl_union_map_free(unionMap);
    return nullptr;
  }
  isl_multi_union_pw_aff *fullMupa =
      isl_multi_union_pw_aff_from_union_map(unionMap);
  if (!fullMupa) {
    error = "isl_multi_union_pw_aff_from_union_map failed";
    isl_schedule_free(sched);
    return nullptr;
  }
  sched = isl_schedule_insert_partial_schedule(sched, fullMupa);
  if (!sched)
    error = "isl_schedule_insert_partial_schedule failed";
  return sched;
}

static bool derivedMapLooksLikeFalseStmtFirstOrder(llvm::StringRef mapText,
                                                   unsigned nLoopDims) {
  if (!isAvailableText(mapText) || nLoopDims == 0)
    return false;
  std::string pattern = " -> [0,";
  if (mapText.contains(pattern))
    return true;
  pattern = " -> [1,";
  if (mapText.contains(pattern))
    return true;
  return false;
}

} // namespace

void mlir::streamhls::polyhedral::buildOriginalIslSchedule(
    PolyhedralScop &scop, IslCtxOwner &ctxOwner) {
  scop.originalSchedule = OwnedIslSchedule{};
  scop.originalScheduleText.clear();
  scop.originalScheduleStatus = "unavailable";
  scop.originalScheduleReason.clear();
  scop.scheduleSource = "unavailable";
  scop.derivedScheduleMapText.clear();
  scop.scheduleSemanticsClass = "unavailable";
  scop.scheduleDimensionOrder = "unknown";
  scop.scheduleFalseOrderGuard = false;

  isl_ctx *ctx = ctxOwner.get();
  if (!ctx) {
    scop.originalScheduleReason = "isl_ctx unavailable";
    return;
  }

  if (scop.statements.empty()) {
    scop.originalScheduleReason = "no statements";
    return;
  }

  llvm::SmallVector<const PolyhedralStmt *, 8> ordered;
  for (const PolyhedralStmt &stmt : scop.statements)
    ordered.push_back(&stmt);
  llvm::sort(ordered, [](const PolyhedralStmt *a, const PolyhedralStmt *b) {
    return a->lexicalOrder < b->lexicalOrder;
  });

  if (detectMixedDepthInterleaving(ordered)) {
    scop.originalScheduleStatus = "unsupported";
    scop.originalScheduleReason = "unsupported_mixed_depth_schedule";
    scop.scheduleSemanticsClass = "unsupported_mixed_depth_schedule";
    return;
  }

  llvm::SmallVector<StmtRun, 4> runs = groupStatementsIntoRuns(ordered);
  bool hasInterleaved = false;
  bool hasSequentialBlocks = false;
  for (const StmtRun &run : runs) {
    if (run.stmts.size() > 1)
      hasInterleaved = true;
    else
      hasSequentialBlocks = true;
  }

  isl_schedule *accum = nullptr;
  std::string firstFailure;
  unsigned blockOrder = 0;

  if (!hasInterleaved && hasSequentialBlocks) {
    std::string error;
    accum = buildSequentialUnionSchedule(ctx, runs, error);
    if (!accum) {
      scop.originalScheduleReason =
          error.empty() ? "sequential union schedule build failed" : error;
      scop.originalScheduleStatus = "unsupported";
      return;
    }
    scop.scheduleDimensionOrder = "stmt_block_then_loop_dims";
  } else {
    for (const StmtRun &run : runs) {
      std::string error;
      isl_schedule *runSched = nullptr;
      if (run.stmts.size() > 1) {
        runSched = buildInterleavedGroupSchedule(ctx, run.stmts, error);
        if (runSched && hasSequentialBlocks)
          scop.scheduleDimensionOrder = "unknown";
        else if (runSched)
          scop.scheduleDimensionOrder = "loop_dims_then_stmt_order";
      } else {
        runSched = buildSequentialStmtSchedule(ctx, *run.stmts[0], blockOrder, error);
        if (runSched && hasInterleaved)
          scop.scheduleDimensionOrder = "unknown";
        else if (runSched)
          scop.scheduleDimensionOrder = "stmt_block_then_loop_dims";
        ++blockOrder;
      }

      if (!runSched) {
        if (firstFailure.empty())
          firstFailure = error.empty() ? "run schedule build failed" : error;
        if (error == "unsupported_rank_mismatch")
          scop.scheduleSemanticsClass = "unsupported_rank_mismatch";
        else if (error == "unsupported_local_dims")
          scop.scheduleSemanticsClass = "unsupported_local_dims";
        else if (error == "unsupported_mixed_depth_schedule")
          scop.scheduleSemanticsClass = "unsupported_mixed_depth_schedule";
        continue;
      }

      accum = accum ? isl_schedule_sequence(accum, runSched) : runSched;
    }
  }

  if (!accum) {
    scop.originalScheduleReason =
        firstFailure.empty() ? "no statement schedules built" : firstFailure;
    scop.originalScheduleStatus = "unsupported";
    if (scop.scheduleSemanticsClass == "unavailable")
      scop.scheduleSemanticsClass = "unavailable";
    return;
  }

  scop.originalSchedule = OwnedIslSchedule(accum);
  scop.originalScheduleText = scop.originalSchedule.toString();

  isl_union_map *derived = isl_schedule_get_map(isl_schedule_copy(accum));
  if (derived) {
    scop.derivedScheduleMapText =
        islObjectToCString(isl_union_map_to_str(derived));
    isl_union_map_free(derived);
  } else {
    scop.derivedScheduleMapText =
        unavailableIslText("isl_schedule_get_map failed");
  }

  if (hasInterleaved && !hasSequentialBlocks) {
    scop.scheduleDimensionOrder = "loop_dims_then_stmt_order";
    unsigned nDim = ordered.front()->loopBand.size();
    if (derivedMapLooksLikeFalseStmtFirstOrder(scop.derivedScheduleMapText,
                                               nDim)) {
      scop.scheduleFalseOrderGuard = true;
      scop.originalScheduleStatus = "unsupported";
      scop.originalScheduleReason = "schedule_false_order_guard";
      scop.scheduleSemanticsClass = "unavailable";
      scop.scheduleSource = "unavailable";
      return;
    }
    scop.scheduleSemanticsClass = "faithful_simple_loop_nest";
    scop.originalScheduleStatus = "available";
    scop.scheduleSource = "isl_schedule_tree";
    return;
  }

  if (!hasInterleaved && hasSequentialBlocks && !firstFailure.empty()) {
    scop.scheduleSemanticsClass = "partial_mixed_depth";
    scop.originalScheduleStatus = "partial";
    scop.scheduleSource = "unavailable";
    scop.originalScheduleReason = firstFailure;
    return;
  }

  if (!hasInterleaved && hasSequentialBlocks) {
    scop.scheduleDimensionOrder = "stmt_block_then_loop_dims";
    scop.scheduleSemanticsClass = "faithful_simple_loop_nest";
    scop.originalScheduleStatus = "available";
    scop.scheduleSource = "isl_schedule_tree";
    return;
  }

  if (hasInterleaved && hasSequentialBlocks) {
    scop.scheduleSemanticsClass = "partial_mixed_depth";
    scop.originalScheduleStatus = "partial";
    scop.scheduleSource = "unavailable";
    scop.originalScheduleReason =
        "mixed interleaved and sequential loop blocks";
    if (hasInterleaved) {
      unsigned nDim = ordered.front()->loopBand.size();
      if (derivedMapLooksLikeFalseStmtFirstOrder(scop.derivedScheduleMapText,
                                                 nDim))
        scop.scheduleFalseOrderGuard = true;
    }
    return;
  }

  scop.scheduleSemanticsClass = "unavailable";
  scop.originalScheduleStatus = "unsupported";
  scop.scheduleSource = "unavailable";
}

isl_union_map *mlir::streamhls::polyhedral::resolveDependenceScheduleMap(
    const PolyhedralScop &scop, IslCtxOwner &ctxOwner,
    llvm::StringRef &scheduleSourceOut) {
  scheduleSourceOut = "unavailable";
  isl_ctx *ctx = ctxOwner.get();
  if (!ctx)
    return nullptr;

  if (isScheduleTreeSemanticsFaithful(scop) &&
      isAvailableText(scop.derivedScheduleMapText)) {
    scheduleSourceOut = "isl_schedule_tree";
    isl_union_map *fromTree =
        isl_union_map_read_from_str(ctx, scop.derivedScheduleMapText.c_str());
    if (fromTree)
      return fromTree;
    isl_schedule *copy = scop.originalSchedule.copy();
    if (copy) {
      isl_union_map *map = isl_schedule_get_map(copy);
      isl_schedule_free(copy);
      if (map)
        return map;
    }
  }

  if (isAvailableText(scop.islScheduleUnionMapText) &&
      scop.islUnionScheduleEntries > 0) {
    scheduleSourceOut = "legacy_flat_map_fallback";
    return isl_union_map_read_from_str(ctx, scop.islScheduleUnionMapText.c_str());
  }

  return nullptr;
}

isl_union_map *mlir::streamhls::polyhedral::buildScheduleLexLtUnionOrder(
    isl_ctx *ctx, isl_union_map *scheduleUnion) {
  (void)ctx;
  if (!scheduleUnion || isl_union_map_is_empty(scheduleUnion))
    return nullptr;
  return isl_union_map_lex_lt_union_map(isl_union_map_copy(scheduleUnion),
                                        isl_union_map_copy(scheduleUnion));
}

#else

OwnedIslSchedule::OwnedIslSchedule(isl_schedule *) {}
OwnedIslSchedule::OwnedIslSchedule(OwnedIslSchedule &&) noexcept {}
OwnedIslSchedule &OwnedIslSchedule::operator=(OwnedIslSchedule &&) noexcept {
  return *this;
}
OwnedIslSchedule::~OwnedIslSchedule() {}

void mlir::streamhls::polyhedral::buildOriginalIslSchedule(
    PolyhedralScop &scop, IslCtxOwner &) {
  scop.originalScheduleStatus = "unavailable";
  scop.originalScheduleReason = "STREAMHLS_ENABLE_POLYHEDRAL=OFF";
  scop.scheduleSource = "unavailable";
  scop.scheduleSemanticsClass = "unavailable";
}

#endif

const char *mlir::streamhls::polyhedral::stringifyProducerConsumerOrderClass(
    llvm::StringRef orderClass) {
  if (orderClass == "producer_before_consumer_proven")
    return "producer_before_consumer_proven";
  if (orderClass == "producer_consumer_order_empty")
    return "producer_consumer_order_empty";
  if (orderClass == "producer_consumer_order_unknown")
    return "producer_consumer_order_unknown";
  if (orderClass == "unknown_due_to_untrusted_schedule")
    return "unknown_due_to_untrusted_schedule";
  return "producer_consumer_order_unknown";
}

std::string mlir::streamhls::polyhedral::classifyProducerConsumerOrder(
    const PolyhedralScop &scop, unsigned srcStmtId, unsigned dstStmtId) {
  if (srcStmtId >= scop.statements.size() ||
      dstStmtId >= scop.statements.size())
    return "producer_consumer_order_unknown";

  if (!isScheduleTreeSemanticsFaithful(scop))
    return "unknown_due_to_untrusted_schedule";

  if (srcStmtId == dstStmtId)
    return "producer_before_consumer_proven";

  const PolyhedralStmt &srcStmt = scop.statements[srcStmtId];
  const PolyhedralStmt &dstStmt = scop.statements[dstStmtId];
  if (srcStmt.lexicalOrder < dstStmt.lexicalOrder)
    return "producer_before_consumer_proven";
  if (srcStmt.lexicalOrder > dstStmt.lexicalOrder)
    return "producer_consumer_order_empty";

  return "producer_consumer_order_unknown";
}
