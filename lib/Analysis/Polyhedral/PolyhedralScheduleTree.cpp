#include "streamhls/Analysis/Polyhedral/PolyhedralScheduleTree.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIslEvidence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Block.h"
#include "llvm/ADT/DenseMap.h"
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
  if (cls == "faithful_mixed_regular_nest")
    return "faithful_mixed_regular_nest";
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
  if (order == "loop_tree_mixed_nest")
    return "loop_tree_mixed_nest";
  return "unknown";
}

bool mlir::streamhls::polyhedral::isScheduleTreeSemanticsFaithful(
    const PolyhedralScop &scop) {
  if (scop.originalScheduleStatus != "available" || scop.scheduleFalseOrderGuard)
    return false;
  return scop.scheduleSemanticsClass == "faithful_simple_loop_nest" ||
         scop.scheduleSemanticsClass == "faithful_mixed_regular_nest";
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

struct IrScheduleBuildCtx {
  isl_ctx *ctx = nullptr;
  const PolyhedralScop *scop = nullptr;
  llvm::DenseMap<mlir::Operation *, const PolyhedralStmt *> anchorMap;
  std::string *error = nullptr;
  bool sawIrregularCtrl = false;
  unsigned minStmtLoopDepth = static_cast<unsigned>(-1);
  unsigned maxStmtLoopDepth = 0;
};

static bool isNeutralScheduleOp(mlir::Operation *op) {
  return mlir::isa<mlir::arith::ConstantOp, mlir::arith::AddFOp,
                    mlir::arith::MulFOp, mlir::arith::SubFOp, mlir::arith::DivFOp,
                    mlir::arith::TruncFOp, mlir::arith::ExtFOp, mlir::arith::IndexCastOp,
                    mlir::memref::AllocOp, mlir::memref::AllocaOp,
                    mlir::memref::DeallocOp, mlir::memref::CopyOp,
                    mlir::func::ReturnOp>(op);
}

static bool isScheduleableStmtAnchor(mlir::Operation *op,
                                     const IrScheduleBuildCtx &ctx) {
  return ctx.anchorMap.contains(op);
}

static llvm::SmallVector<mlir::Operation *, 8>
collectBlockScheduleOps(mlir::Block &block, IrScheduleBuildCtx &ctx) {
  llvm::SmallVector<mlir::Operation *, 8> ops;
  for (mlir::Operation &op : block) {
    if (op.hasTrait<mlir::OpTrait::IsTerminator>())
      continue;
    if (isa<mlir::affine::AffineForOp>(&op)) {
      ops.push_back(&op);
      continue;
    }
    if (isa<mlir::affine::AffineIfOp, mlir::scf::ForOp, mlir::scf::IfOp,
            mlir::affine::AffineParallelOp>(&op)) {
      ctx.sawIrregularCtrl = true;
      if (ctx.error)
        *ctx.error = "unsupported_irregular_control";
      return {};
    }
    if (isScheduleableStmtAnchor(&op, ctx)) {
      ops.push_back(&op);
      continue;
    }
    if (isa<mlir::affine::AffineLoadOp>(&op) || isNeutralScheduleOp(&op))
      continue;
    // Skip other compute/arith inside statement bodies; only reject control we
    // cannot schedule faithfully.
    continue;
  }
  return ops;
}

static isl_schedule *buildScheduleForBlock(mlir::Block *block, unsigned depth,
                                           IrScheduleBuildCtx &ctx);
static isl_schedule *buildScheduleForOp(mlir::Operation *op, unsigned depth,
                                          IrScheduleBuildCtx &ctx);

static isl_multi_union_pw_aff *mapToDimension(isl_union_set *uset, unsigned depth);
static isl_schedule *buildStmtLeaf(isl_ctx *ctx, const PolyhedralStmt &stmt,
                                   std::string &error);

static isl_schedule *buildForLoopSchedule(mlir::affine::AffineForOp forOp,
                                          unsigned depth,
                                          IrScheduleBuildCtx &ctx) {
  isl_schedule *child =
      buildScheduleForBlock(forOp.getBody(), depth + 1, ctx);
  if (!child)
    return nullptr;
  isl_union_set *domain = isl_schedule_get_domain(child);
  if (!domain) {
    if (ctx.error)
      *ctx.error = "isl_schedule_get_domain failed";
    isl_schedule_free(child);
    return nullptr;
  }
  isl_multi_union_pw_aff *mupa = mapToDimension(domain, depth);
  if (!mupa) {
    if (ctx.error)
      *ctx.error = "failed to build loop band partial schedule";
    isl_schedule_free(child);
    return nullptr;
  }
  isl_schedule *result = isl_schedule_insert_partial_schedule(child, mupa);
  if (!result && ctx.error)
    *ctx.error = "isl_schedule_insert_partial_schedule failed";
  return result;
}

static isl_schedule *buildStmtAnchorSchedule(const PolyhedralStmt &stmt,
                                             IrScheduleBuildCtx &ctx) {
  unsigned depth = stmt.loopBand.size();
  ctx.minStmtLoopDepth = std::min(ctx.minStmtLoopDepth, depth);
  ctx.maxStmtLoopDepth = std::max(ctx.maxStmtLoopDepth, depth);
  std::string err;
  isl_schedule *leaf = buildStmtLeaf(ctx.ctx, stmt, err);
  if (!leaf && ctx.error)
    *ctx.error = err.empty() ? "failed to build statement leaf" : err;
  return leaf;
}

static isl_schedule *buildScheduleForOp(mlir::Operation *op, unsigned depth,
                                          IrScheduleBuildCtx &ctx) {
  if (auto forOp = mlir::dyn_cast<mlir::affine::AffineForOp>(op))
    return buildForLoopSchedule(forOp, depth, ctx);
  if (auto it = ctx.anchorMap.find(op); it != ctx.anchorMap.end())
    return buildStmtAnchorSchedule(*it->second, ctx);
  if (ctx.error)
    *ctx.error = "missing statement anchor for schedule op";
  return nullptr;
}

static isl_schedule *buildScheduleForBlock(mlir::Block *block, unsigned depth,
                                           IrScheduleBuildCtx &ctx) {
  llvm::SmallVector<mlir::Operation *, 8> ops =
      collectBlockScheduleOps(*block, ctx);
  if (ctx.sawIrregularCtrl)
    return nullptr;
  if (ops.empty()) {
    if (ctx.error)
      *ctx.error = "empty schedule block";
    return nullptr;
  }
  if (ops.size() == 1)
    return buildScheduleForOp(ops.front(), depth, ctx);

  isl_schedule *seq = nullptr;
  for (mlir::Operation *op : ops) {
    isl_schedule *child = buildScheduleForOp(op, depth, ctx);
    if (!child) {
      if (seq)
        isl_schedule_free(seq);
      return nullptr;
    }
    seq = seq ? isl_schedule_sequence(seq, child) : child;
  }
  return seq;
}

static void classifyLoopDepths(const PolyhedralScop &scop,
                               unsigned &minDepth, unsigned &maxDepth) {
  minDepth = static_cast<unsigned>(-1);
  maxDepth = 0;
  for (const PolyhedralStmt &stmt : scop.statements) {
    unsigned depth = stmt.loopBand.size();
    minDepth = std::min(minDepth, depth);
    maxDepth = std::max(maxDepth, depth);
  }
  if (scop.statements.empty()) {
    minDepth = 0;
    maxDepth = 0;
  }
}

static bool scopHasSameDepthInterleavedStmts(const PolyhedralScop &scop) {
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<const PolyhedralStmt *, 4>>
      byInnerLoop;
  for (const PolyhedralStmt &stmt : scop.statements) {
    if (stmt.loopBand.empty())
      continue;
    byInnerLoop[stmt.loopBand.back()].push_back(&stmt);
  }
  for (const auto &entry : byInnerLoop) {
    if (entry.second.size() > 1) {
      unsigned depth = entry.second.front()->loopBand.size();
      for (const PolyhedralStmt *s : entry.second) {
        if (s->loopBand.size() != depth)
          return false;
      }
      return true;
    }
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

  if (!scop.func) {
    scop.originalScheduleReason = "no func op on scop";
    return;
  }

  std::string buildError;
  IrScheduleBuildCtx irCtx;
  irCtx.ctx = ctx;
  irCtx.scop = &scop;
  irCtx.error = &buildError;
  for (const PolyhedralStmt &stmt : scop.statements) {
    if (stmt.anchor)
      irCtx.anchorMap[stmt.anchor] = &stmt;
  }

  mlir::Block &entry = scop.func.getBody().front();
  isl_schedule *sched = buildScheduleForBlock(&entry, 0, irCtx);
  if (!sched) {
    scop.originalScheduleStatus = "unsupported";
    scop.originalScheduleReason =
        buildError.empty() ? "loop-tree schedule build failed" : buildError;
    if (irCtx.sawIrregularCtrl)
      scop.scheduleSemanticsClass = "unsupported_mixed_depth_schedule";
    else if (buildError == "unsupported_rank_mismatch")
      scop.scheduleSemanticsClass = "unsupported_rank_mismatch";
    else if (buildError == "unsupported_local_dims")
      scop.scheduleSemanticsClass = "unsupported_local_dims";
    return;
  }

  scop.originalSchedule = OwnedIslSchedule(sched);
  scop.originalScheduleText = scop.originalSchedule.toString();
  scop.derivedScheduleMap = OwnedIslUnionMap{};

  isl_union_map *derived = isl_schedule_get_map(isl_schedule_copy(sched));
  if (derived) {
    scop.derivedScheduleMap = OwnedIslUnionMap(derived);
    scop.derivedScheduleMapText = scop.derivedScheduleMap.toString();
  } else {
    scop.derivedScheduleMapText =
        unavailableIslText("isl_schedule_get_map failed");
    scop.originalScheduleStatus = "unsupported";
    scop.originalScheduleReason = "isl_schedule_get_map failed";
    return;
  }

  unsigned minDepth = 0;
  unsigned maxDepth = 0;
  classifyLoopDepths(scop, minDepth, maxDepth);
  const bool mixedDepth = minDepth != maxDepth;

  if (mixedDepth)
    scop.scheduleSemanticsClass = "faithful_mixed_regular_nest";
  else
    scop.scheduleSemanticsClass = "faithful_simple_loop_nest";

  if (mixedDepth)
    scop.scheduleDimensionOrder = "loop_tree_mixed_nest";
  else if (scopHasSameDepthInterleavedStmts(scop))
    scop.scheduleDimensionOrder = "loop_dims_then_stmt_order";
  else
    scop.scheduleDimensionOrder = "loop_tree_mixed_nest";

  if (!mixedDepth && scopHasSameDepthInterleavedStmts(scop)) {
    if (derivedMapLooksLikeFalseStmtFirstOrder(scop.derivedScheduleMapText,
                                               maxDepth)) {
      scop.scheduleFalseOrderGuard = true;
      scop.originalScheduleStatus = "unsupported";
      scop.originalScheduleReason = "schedule_false_order_guard";
      scop.scheduleSemanticsClass = "unavailable";
      scop.scheduleSource = "unavailable";
      return;
    }
  }

  scop.originalScheduleStatus = "available";
  scop.scheduleSource = "isl_schedule_tree";
}

isl_union_map *mlir::streamhls::polyhedral::resolveDependenceScheduleMap(
    const PolyhedralScop &scop, IslCtxOwner &ctxOwner,
    llvm::StringRef &scheduleSourceOut,
    PolyhedralIslEvidenceSummary *evidenceSummary) {
  scheduleSourceOut = "unavailable";
  isl_ctx *ctx = ctxOwner.get();
  if (!ctx)
    return nullptr;

  if (isScheduleTreeSemanticsFaithful(scop) && scop.derivedScheduleMap) {
    scheduleSourceOut = "isl_schedule_tree";
    return scop.derivedScheduleMap.copy();
  }

  if (isScheduleTreeSemanticsFaithful(scop) &&
      isAvailableText(scop.derivedScheduleMapText)) {
    scheduleSourceOut = "isl_schedule_tree";
    if (evidenceSummary)
      recordTextReparseFallback(*evidenceSummary, "schedule",
                                "derived schedule map text reparse");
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
    if (evidenceSummary)
      recordTextReparseFallback(*evidenceSummary, "schedule",
                                "legacy schedule union map text reparse");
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
