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

static isl_set *readIslSet(isl_ctx *ctx, llvm::StringRef text) {
  if (!isAvailableText(text))
    return nullptr;
  return isl_set_read_from_str(ctx, text.str().c_str());
}

static isl_schedule *buildStmtBandSchedule(isl_ctx *ctx, isl_set *domain,
                                           unsigned lexicalOrder,
                                           std::string &error) {
  if (!domain) {
    error = "null statement domain";
    return nullptr;
  }

  unsigned nDim = isl_set_dim(domain, isl_dim_set);
  isl_union_set *ust = isl_union_set_from_set(isl_set_copy(domain));
  isl_schedule *leaf = isl_schedule_from_domain(ust);
  if (!leaf) {
    error = "isl_schedule_from_domain failed";
    return nullptr;
  }

  isl_space *dimSpace = isl_set_get_space(domain);
  isl_space *outSpace = isl_space_add_dims(isl_space_copy(dimSpace), isl_dim_out, 1);
  isl_space *mapSpace =
      isl_space_map_from_domain_and_range(isl_space_copy(dimSpace), outSpace);
  isl_local_space *ls = isl_local_space_from_space(isl_space_domain(isl_space_copy(mapSpace)));

  isl_pw_aff_list *affs = isl_pw_aff_list_alloc(ctx, nDim + 1);
  isl_set *domSet = isl_set_copy(domain);
  for (unsigned i = 0; i < nDim; ++i) {
    isl_pw_aff *var =
        isl_pw_aff_var_on_domain(isl_local_space_copy(ls), isl_dim_set, i);
    affs = isl_pw_aff_list_add(affs, var);
  }
  isl_pw_aff *lex = isl_pw_aff_val_on_domain(
      isl_set_copy(domSet),
      isl_val_int_from_si(ctx, static_cast<int>(lexicalOrder)));
  affs = isl_pw_aff_list_add(affs, lex);
  isl_local_space_free(ls);
  isl_set_free(domSet);

  isl_multi_pw_aff *mpa = isl_multi_pw_aff_from_pw_aff_list(mapSpace, affs);
  if (!mpa) {
    isl_schedule_free(leaf);
    error = "isl_multi_pw_aff_from_pw_aff_list failed";
    return nullptr;
  }

  isl_multi_union_pw_aff *mupa =
      isl_multi_union_pw_aff_from_multi_pw_aff(mpa);
  isl_schedule *result = isl_schedule_insert_partial_schedule(leaf, mupa);
  if (!result)
    error = "isl_schedule_insert_partial_schedule failed";
  return result;
}

static bool domainHasUnsupportedLocals(isl_set *set) {
  if (!set)
    return true;
  return isl_set_dim(set, isl_dim_div) > 0;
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

  isl_schedule *accum = nullptr;
  unsigned failed = 0;
  std::string firstFailure;

  for (const PolyhedralStmt *stmt : ordered) {
    if (!isAvailableText(stmt->islDomainText)) {
      ++failed;
      if (firstFailure.empty())
        firstFailure = "statement domain unavailable";
      continue;
    }

    isl_set *domain = readIslSet(ctx, stmt->islDomainText);
    if (!domain) {
      ++failed;
      if (firstFailure.empty())
        firstFailure = "failed to parse statement ISL domain";
      continue;
    }

    if (domainHasUnsupportedLocals(domain)) {
      isl_set_free(domain);
      ++failed;
      if (firstFailure.empty())
        firstFailure = "unsupported_local_dims";
      continue;
    }

    unsigned nDim = isl_set_dim(domain, isl_dim_set);
    if (!stmt->loopBand.empty() && nDim != stmt->loopBand.size()) {
      isl_set_free(domain);
      ++failed;
      if (firstFailure.empty())
        firstFailure = "unsupported_rank_mismatch";
      continue;
    }

    std::string stmtError;
    isl_schedule *stmtSched =
        buildStmtBandSchedule(ctx, domain, stmt->lexicalOrder, stmtError);
    isl_set_free(domain);
    if (!stmtSched) {
      ++failed;
      if (firstFailure.empty())
        firstFailure = stmtError.empty() ? "stmt schedule build failed"
                                         : stmtError;
      continue;
    }

    if (!accum)
      accum = stmtSched;
    else
      accum = isl_schedule_sequence(accum, stmtSched);
  }

  if (!accum) {
    scop.originalScheduleReason =
        firstFailure.empty() ? "no statement schedules built" : firstFailure;
    scop.originalScheduleStatus = "unsupported";
    scop.scheduleSource = "legacy_flat_map_fallback";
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

  if (failed == 0) {
    scop.originalScheduleStatus = "available";
    scop.scheduleSource = "isl_schedule_tree";
    return;
  }

  scop.originalScheduleStatus = "partial";
  scop.scheduleSource = "isl_schedule_tree";
  scop.originalScheduleReason =
      firstFailure.empty()
          ? "some statements skipped during schedule tree construction"
          : firstFailure;
}

isl_union_map *mlir::streamhls::polyhedral::resolveDependenceScheduleMap(
    const PolyhedralScop &scop, IslCtxOwner &ctxOwner,
    llvm::StringRef &scheduleSourceOut) {
  scheduleSourceOut = "unavailable";
  isl_ctx *ctx = ctxOwner.get();
  if (!ctx)
    return nullptr;

  if (scop.originalSchedule &&
      (scop.originalScheduleStatus == "available" ||
       scop.originalScheduleStatus == "partial") &&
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
  return "producer_consumer_order_unknown";
}

std::string mlir::streamhls::polyhedral::classifyProducerConsumerOrder(
    const PolyhedralScop &scop, unsigned srcStmtId, unsigned dstStmtId) {
  if (srcStmtId >= scop.statements.size() ||
      dstStmtId >= scop.statements.size())
    return "producer_consumer_order_unknown";

  if (scop.scheduleSource == "isl_schedule_tree" &&
      scop.originalScheduleStatus == "available") {
    if (srcStmtId == dstStmtId)
      return "producer_before_consumer_proven";
    const PolyhedralStmt &srcStmt = scop.statements[srcStmtId];
    const PolyhedralStmt &dstStmt = scop.statements[dstStmtId];
    if (srcStmt.lexicalOrder < dstStmt.lexicalOrder)
      return "producer_before_consumer_proven";
    if (srcStmt.lexicalOrder > dstStmt.lexicalOrder)
      return "producer_consumer_order_empty";
  }

  const PolyhedralStmt &srcStmt = scop.statements[srcStmtId];
  const PolyhedralStmt &dstStmt = scop.statements[dstStmtId];
  if (srcStmt.lexicalOrder < dstStmt.lexicalOrder) {
    if (scop.scheduleSource == "legacy_flat_map_fallback")
      return "producer_before_consumer_proven";
  }

  if (scop.scheduleSource == "unavailable" ||
      scop.originalScheduleStatus == "unsupported")
    return "producer_consumer_order_unknown";

  if (srcStmt.lexicalOrder < dstStmt.lexicalOrder)
    return "producer_before_consumer_proven";

  return "producer_consumer_order_unknown";
}
