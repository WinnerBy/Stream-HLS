#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceDistance.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/constraint.h"
#include "isl/map.h"
#include "isl/space.h"
#include "isl/val.h"
#endif

#include <optional>

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyDistanceSource(
    PolyhedralDistanceSource source) {
  switch (source) {
  case PolyhedralDistanceSource::Isl:
    return "isl";
  case PolyhedralDistanceSource::IslReparsed:
    return "isl_reparsed";
  case PolyhedralDistanceSource::TextFallback:
    return "text_fallback";
  case PolyhedralDistanceSource::Unavailable:
    return "unavailable";
  }
  return "unavailable";
}

const char *mlir::streamhls::polyhedral::stringifyDistanceComponentKind(
    PolyhedralDistanceComponentKind kind) {
  switch (kind) {
  case PolyhedralDistanceComponentKind::Zero:
    return "zero";
  case PolyhedralDistanceComponentKind::Constant:
    return "constant";
  case PolyhedralDistanceComponentKind::Symbolic:
    return "symbolic";
  case PolyhedralDistanceComponentKind::Unknown:
    return "unknown";
  }
  return "unknown";
}

namespace {

static bool relationNonEmpty(llvm::StringRef text) {
  if (text.empty() || text.starts_with("<unavailable"))
    return false;
  llvm::StringRef trimmed = text.trim();
  return trimmed != "{ }" && trimmed != "{  }";
}

static llvm::StringRef extractDstTuple(llvm::StringRef segment) {
  size_t arrow = segment.find("->");
  if (arrow == llvm::StringRef::npos)
    return segment;
  llvm::StringRef rhs = segment.slice(arrow + 2, segment.size()).trim();
  size_t open = rhs.find('[');
  size_t close = rhs.find(']');
  if (open == llvm::StringRef::npos || close == llvm::StringRef::npos ||
      close <= open)
    return llvm::StringRef();
  return rhs.slice(open + 1, close);
}

static std::optional<int64_t> parseConstantOffset(llvm::StringRef assignment) {
  assignment = assignment.trim();
  size_t eq = assignment.find('=');
  if (eq == llvm::StringRef::npos)
    return std::nullopt;
  llvm::StringRef lhs = assignment.slice(0, eq).trim();
  llvm::StringRef rhs = assignment.slice(eq + 1, assignment.size()).trim();
  if (!lhs.ends_with("'"))
    return std::nullopt;
  llvm::StringRef base = lhs.drop_back().trim();

  if (rhs == base)
    return 0;

  if (rhs.starts_with(base)) {
    llvm::StringRef tail = rhs.drop_front(base.size()).trim();
    if (tail.starts_with("+")) {
      int64_t offset = 0;
      if (!tail.drop_front().trim().getAsInteger(10, offset))
        return offset;
    }
  }

  if (rhs.ends_with(base)) {
    llvm::StringRef head = rhs.drop_back(base.size()).trim();
    if (head.ends_with("+")) {
      int64_t offset = 0;
      if (!head.drop_back().trim().getAsInteger(10, offset))
        return offset;
    }
  }

  return std::nullopt;
}

static PolyhedralDistanceVector
summarizeDependenceDistanceTextFallback(llvm::StringRef relationText) {
  PolyhedralDistanceVector result;
  result.source = PolyhedralDistanceSource::TextFallback;
  result.reason = "legacy textual destination-tuple parser";
  result.scheduleDelta = "unknown";

  if (!relationNonEmpty(relationText)) {
    result.source = PolyhedralDistanceSource::Unavailable;
    result.summary = "empty dependence relation";
    result.scheduleDelta = "unavailable";
    result.hasUnknown = true;
    return result;
  }

  llvm::StringRef dstTuple = extractDstTuple(relationText);
  if (dstTuple.empty()) {
    result.summary = "could not parse destination tuple for distance summary";
    result.hasUnknown = true;
    return result;
  }

  llvm::SmallVector<llvm::StringRef, 4> assignments;
  dstTuple.split(assignments, ',');
  bool sawAssignment = false;
  bool allSameIteration = true;
  std::optional<int64_t> firstNonZeroOffset;

  for (llvm::StringRef assignment : assignments) {
    assignment = assignment.trim();
    if (!assignment.contains('='))
      continue;
    sawAssignment = true;
    std::optional<int64_t> offset = parseConstantOffset(assignment);
    if (!offset) {
      allSameIteration = false;
      PolyhedralDistanceComponent comp;
      comp.dim = result.components.size();
      comp.kind = PolyhedralDistanceComponentKind::Unknown;
      comp.reason = "text fallback could not parse assignment";
      result.components.push_back(std::move(comp));
      continue;
    }
    PolyhedralDistanceComponent comp;
    comp.dim = result.components.size();
    comp.value = *offset;
    comp.kind = *offset == 0 ? PolyhedralDistanceComponentKind::Zero
                             : PolyhedralDistanceComponentKind::Constant;
    result.components.push_back(comp);

    if (*offset != 0)
      allSameIteration = false;
    if (*offset != 0) {
      if (!firstNonZeroOffset)
        firstNonZeroOffset = *offset;
      else if (*firstNonZeroOffset != *offset) {
        result.summary = "mixed constant offsets across dimensions";
        result.scheduleDelta = "symbolic";
        result.hasUnknown = true;
        result.isCompleteConstant = false;
        return result;
      }
    }
  }

  if (!sawAssignment) {
    result.summary = "destination tuple has no index equalities";
    result.hasUnknown = true;
    return result;
  }

  if (allSameIteration) {
    result.summary = "same iteration indices";
    result.scheduleDelta = "lexical order only or same loop iteration";
    result.isCompleteConstant = true;
    return result;
  }

  if (firstNonZeroOffset) {
    result.summary =
        "+" + std::to_string(*firstNonZeroOffset) + " in dimension 0";
    result.scheduleDelta = "positive_constant";
    result.isCompleteConstant = true;
    return result;
  }

  result.summary = "could not extract affine distance summary";
  result.hasUnknown = true;
  return result;
}

#if STREAMHLS_ENABLE_POLYHEDRAL

// ISL equality convention: sum(coeff * var) + constant = 0.
// For out_k - in_k = d we expect coeff_out[k]=1, coeff_in[k]=-1, constant=-d.
static bool islValToInt64(isl_val *val, int64_t &out) {
  if (!val || isl_val_is_nan(val) || !isl_val_is_int(val))
    return false;
  out = isl_val_get_num_si(val);
  return true;
}

static bool constraintInvolvesDim(isl_constraint *constraint,
                                  enum isl_dim_type type, unsigned pos) {
  if (!isl_constraint_involves_dims(constraint, type, pos, 1))
    return false;
  isl_val *coeff = isl_constraint_get_coefficient_val(constraint, type, pos);
  bool nonzero = coeff && !isl_val_is_zero(coeff);
  if (coeff)
    isl_val_free(coeff);
  return nonzero;
}

static bool constraintInvolvesAnyOtherDim(isl_constraint *constraint,
                                          enum isl_dim_type type,
                                          unsigned skipPos, unsigned count) {
  for (unsigned pos = 0; pos < count; ++pos) {
    if (pos == skipPos)
      continue;
    if (constraintInvolvesDim(constraint, type, pos))
      return true;
  }
  return false;
}

static std::optional<int64_t>
extractDimDistanceFromEquality(isl_constraint *constraint, unsigned dim) {
  if (!isl_constraint_is_equality(constraint))
    return std::nullopt;

  unsigned nIn = isl_constraint_dim(constraint, isl_dim_in);
  unsigned nOut = isl_constraint_dim(constraint, isl_dim_out);
  unsigned nParam = isl_constraint_dim(constraint, isl_dim_param);
  if (dim >= nIn || dim >= nOut)
    return std::nullopt;

  if (nParam > 0 &&
      isl_constraint_involves_dims(constraint, isl_dim_param, 0, nParam))
    return std::nullopt;

  if (constraintInvolvesAnyOtherDim(constraint, isl_dim_in, dim, nIn) ||
      constraintInvolvesAnyOtherDim(constraint, isl_dim_out, dim, nOut))
    return std::nullopt;

  if (!constraintInvolvesDim(constraint, isl_dim_out, dim) &&
      !constraintInvolvesDim(constraint, isl_dim_in, dim))
    return std::nullopt;

  isl_val *cOutVal = isl_constraint_get_coefficient_val(constraint, isl_dim_out,
                                                        static_cast<int>(dim));
  isl_val *cInVal = isl_constraint_get_coefficient_val(constraint, isl_dim_in,
                                                       static_cast<int>(dim));
  isl_val *cConstVal = isl_constraint_get_constant_val(constraint);

  int64_t cOut = 0;
  int64_t cIn = 0;
  int64_t constant = 0;
  bool ok = islValToInt64(cOutVal, cOut) && islValToInt64(cInVal, cIn) &&
            islValToInt64(cConstVal, constant);
  if (cOutVal)
    isl_val_free(cOutVal);
  if (cInVal)
    isl_val_free(cInVal);
  if (cConstVal)
    isl_val_free(cConstVal);
  if (!ok || cOut == 0)
    return std::nullopt;

  // Require out_coeff + in_coeff == 0 (pure offset between paired dims).
  if (cOut + cIn != 0)
    return std::nullopt;

  if (constant % cOut != 0)
    return std::nullopt;

  int64_t distance = -constant / cOut;
  return distance;
}

static std::optional<std::string>
extractSymbolicDimDistanceFromEquality(isl_constraint *constraint, unsigned dim,
                                       isl_basic_map *bmap) {
  if (!isl_constraint_is_equality(constraint))
    return std::nullopt;

  unsigned nIn = isl_constraint_dim(constraint, isl_dim_in);
  unsigned nOut = isl_constraint_dim(constraint, isl_dim_out);
  unsigned nParam = isl_constraint_dim(constraint, isl_dim_param);
  if (dim >= nIn || dim >= nOut || nParam == 0)
    return std::nullopt;

  if (constraintInvolvesAnyOtherDim(constraint, isl_dim_in, dim, nIn) ||
      constraintInvolvesAnyOtherDim(constraint, isl_dim_out, dim, nOut))
    return std::nullopt;

  if (!constraintInvolvesDim(constraint, isl_dim_out, dim) &&
      !constraintInvolvesDim(constraint, isl_dim_in, dim))
    return std::nullopt;

  isl_val *cOutVal = isl_constraint_get_coefficient_val(constraint, isl_dim_out,
                                                        static_cast<int>(dim));
  isl_val *cInVal = isl_constraint_get_coefficient_val(constraint, isl_dim_in,
                                                       static_cast<int>(dim));
  isl_val *cConstVal = isl_constraint_get_constant_val(constraint);
  int64_t cOut = 0;
  int64_t cIn = 0;
  int64_t constant = 0;
  bool ok = islValToInt64(cOutVal, cOut) && islValToInt64(cInVal, cIn) &&
            islValToInt64(cConstVal, constant);
  if (cOutVal)
    isl_val_free(cOutVal);
  if (cInVal)
    isl_val_free(cInVal);
  if (cConstVal)
    isl_val_free(cConstVal);
  if (!ok || cOut == 0 || cOut + cIn != 0)
    return std::nullopt;

  isl_space *space = isl_basic_map_get_space(bmap);
  std::string expression;
  unsigned paramTerms = 0;
  for (unsigned p = 0; p < nParam; ++p) {
    if (!constraintInvolvesDim(constraint, isl_dim_param, p))
      continue;
    isl_val *cParamVal =
        isl_constraint_get_coefficient_val(constraint, isl_dim_param,
                                           static_cast<int>(p));
    int64_t cParam = 0;
    if (!cParamVal || !islValToInt64(cParamVal, cParam)) {
      if (cParamVal)
        isl_val_free(cParamVal);
      isl_space_free(space);
      return std::nullopt;
    }
    isl_val_free(cParamVal);
    if (cParam == 0)
      continue;
    if (cParam % cOut != 0) {
      isl_space_free(space);
      return std::nullopt;
    }
    int64_t normalized = -cParam / cOut;
    const char *name = isl_space_get_dim_name(space, isl_dim_param, p);
    std::string term = name ? name : ("p" + std::to_string(p));
    if (normalized == -1)
      expression = term;
    else if (normalized == 1)
      expression = "-" + term;
    else
      expression = std::to_string(normalized) + "*" + term;
    ++paramTerms;
  }
  isl_space_free(space);

  if (paramTerms == 0)
    return std::nullopt;
  if (paramTerms > 1)
    return std::nullopt;

  if (constant != 0) {
    if (constant % cOut != 0)
      return std::nullopt;
    int64_t offset = -constant / cOut;
    if (offset > 0)
      expression += "+" + std::to_string(offset);
    else if (offset < 0)
      expression += std::to_string(offset);
  }

  return expression;
}

struct BasicMapDistanceCtx {
  llvm::SmallVector<std::optional<int64_t>, 8> perDim;
  llvm::SmallVector<std::optional<std::string>, 8> perDimSymbolic;
  bool sawPiecewiseConflict = false;
};

static isl_stat collectBasicMapDistances(__isl_take isl_basic_map *bmap,
                                         void *user) {
  auto *ctx = static_cast<BasicMapDistanceCtx *>(user);
  unsigned nIn = isl_basic_map_dim(bmap, isl_dim_in);
  unsigned nOut = isl_basic_map_dim(bmap, isl_dim_out);
  unsigned nDim = std::max(nIn, nOut);
  if (ctx->perDim.size() < nDim)
    ctx->perDim.resize(nDim);

  struct ConstraintCtx {
    BasicMapDistanceCtx *mapCtx;
    unsigned nDim;
    isl_basic_map *bmap;
  } cctx{ctx, nDim, bmap};

  auto fn = +[](isl_constraint *constraint, void *user) -> isl_stat {
    auto *cctx = static_cast<ConstraintCtx *>(user);
    for (unsigned dim = 0; dim < cctx->nDim; ++dim) {
      std::optional<int64_t> dist =
          extractDimDistanceFromEquality(constraint, dim);
      if (dist) {
        auto &slot = cctx->mapCtx->perDim[dim];
        if (!slot)
          slot = *dist;
        else if (*slot != *dist)
          cctx->mapCtx->sawPiecewiseConflict = true;
        continue;
      }
      std::optional<std::string> symDist =
          extractSymbolicDimDistanceFromEquality(constraint, dim, cctx->bmap);
      if (!symDist)
        continue;
      if (cctx->mapCtx->perDimSymbolic.size() <= dim)
        cctx->mapCtx->perDimSymbolic.resize(dim + 1);
      auto &symSlot = cctx->mapCtx->perDimSymbolic[dim];
      if (!symSlot)
        symSlot = *symDist;
      else if (*symSlot != *symDist)
        cctx->mapCtx->sawPiecewiseConflict = true;
    }
    isl_constraint_free(constraint);
    return isl_stat_ok;
  };

  isl_stat stat = isl_basic_map_foreach_constraint(bmap, fn, &cctx);
  isl_basic_map_free(bmap);
  return stat;
}

static void mergeBasicMapDistances(
    llvm::SmallVector<std::optional<int64_t>, 8> &accum,
    const llvm::SmallVector<std::optional<int64_t>, 8> &next,
    const llvm::SmallVector<std::optional<std::string>, 8> &nextSymbolic,
    llvm::SmallVector<std::optional<std::string>, 8> &accumSymbolic,
    bool piecewiseConflict) {
  unsigned nDim = std::max({accum.size(), next.size(), nextSymbolic.size()});
  if (accum.size() < nDim)
    accum.resize(nDim);
  if (accumSymbolic.size() < nDim)
    accumSymbolic.resize(nDim);
  for (unsigned dim = 0; dim < nDim; ++dim) {
    std::optional<int64_t> value =
        dim < next.size() ? next[dim] : std::nullopt;
    std::optional<std::string> symValue =
        dim < nextSymbolic.size() ? nextSymbolic[dim] : std::nullopt;
    if (piecewiseConflict) {
      accum[dim] = std::nullopt;
      accumSymbolic[dim] = std::nullopt;
    } else if (symValue) {
      if (!accumSymbolic[dim])
        accumSymbolic[dim] = *symValue;
      else if (*accumSymbolic[dim] != *symValue)
        accumSymbolic[dim] = std::nullopt;
      accum[dim] = std::nullopt;
    } else if (!value) {
      continue;
    } else if (!accum[dim])
      accum[dim] = *value;
    else if (*accum[dim] != *value)
      accum[dim] = std::nullopt;
  }
}

static PolyhedralDistanceVector
buildVectorFromIslAccum(
    const llvm::SmallVector<std::optional<int64_t>, 8> &accum,
    const llvm::SmallVector<std::optional<std::string>, 8> &accumSymbolic,
    PolyhedralDistanceSource source) {
  PolyhedralDistanceVector result;
  result.source = source;
  result.reason = "extracted from ISL equality constraints on dependence map";

  bool allZero = true;
  bool anySymbolic = false;

  unsigned nDim = std::max(accum.size(), accumSymbolic.size());
  for (unsigned dim = 0; dim < nDim; ++dim) {
    PolyhedralDistanceComponent comp;
    comp.dim = dim;
    std::optional<std::string> sym =
        dim < accumSymbolic.size() ? accumSymbolic[dim] : std::nullopt;
    if (sym && !sym->empty()) {
      comp.kind = PolyhedralDistanceComponentKind::Symbolic;
      comp.expression = *sym;
      comp.reason = "extracted symbolic parameter distance from ISL equality";
      anySymbolic = true;
      allZero = false;
      result.hasUnknown = false;
    } else if (dim < accum.size() && accum[dim]) {
      comp.value = *accum[dim];
      if (*accum[dim] == 0) {
        comp.kind = PolyhedralDistanceComponentKind::Zero;
        comp.expression = "0";
      } else {
        comp.kind = PolyhedralDistanceComponentKind::Constant;
        comp.expression = std::to_string(*accum[dim]);
        allZero = false;
      }
    } else {
      comp.kind = PolyhedralDistanceComponentKind::Unknown;
      comp.reason = "no defining equality or piecewise mismatch across basic maps";
      result.hasUnknown = true;
      allZero = false;
    }
    result.components.push_back(comp);
  }

  if (result.components.empty()) {
    result.summary = "dependence map has no paired input/output dimensions";
    result.hasUnknown = true;
    result.scheduleDelta = "unknown";
    return result;
  }

  if (result.hasUnknown) {
    result.summary = "partial or piecewise dependence distance";
    result.scheduleDelta = "unknown";
    result.isCompleteConstant = false;
    return result;
  }

  if (anySymbolic) {
    result.summary = "symbolic parameter distance";
    result.scheduleDelta = "symbolic";
    result.isCompleteConstant = false;
    return result;
  }

  result.isCompleteConstant = true;
  if (allZero) {
    result.summary = "same iteration indices";
    result.scheduleDelta = "lexical order only or same loop iteration";
    return result;
  }

  std::string vectorText = "[";
  for (unsigned i = 0; i < result.components.size(); ++i) {
    if (i)
      vectorText += ", ";
    vectorText += std::to_string(result.components[i].value);
  }
  vectorText += "]";
  result.summary = "constant distance vector " + vectorText;
  result.scheduleDelta = "positive_constant";
  return result;
}

static PolyhedralDistanceVector
computeIslBackedDistanceFromMap(isl_map *map, PolyhedralDistanceSource source) {
  PolyhedralDistanceVector unavailable;
  unavailable.source = PolyhedralDistanceSource::Unavailable;
  unavailable.summary = "null dependence map";
  unavailable.hasUnknown = true;

  if (!map)
    return unavailable;

  llvm::SmallVector<std::optional<int64_t>, 8> accum;
  llvm::SmallVector<std::optional<std::string>, 8> accumSymbolic;
  struct MapCtx {
    llvm::SmallVector<std::optional<int64_t>, 8> *accum;
    llvm::SmallVector<std::optional<std::string>, 8> *accumSymbolic;
  } mapCtx{&accum, &accumSymbolic};

  auto mapFn = +[](isl_basic_map *bmap, void *user) -> isl_stat {
    auto *mapCtx = static_cast<MapCtx *>(user);
    BasicMapDistanceCtx bctx;
    isl_stat stat = collectBasicMapDistances(bmap, &bctx);
    mergeBasicMapDistances(*mapCtx->accum, bctx.perDim, bctx.perDimSymbolic,
                           *mapCtx->accumSymbolic, bctx.sawPiecewiseConflict);
    return stat;
  };

  isl_map_foreach_basic_map(map, mapFn, &mapCtx);
  PolyhedralDistanceVector result =
      buildVectorFromIslAccum(accum, accumSymbolic, source);
  if (result.hasUnknown && result.components.empty())
    return unavailable;
  return result;
}

static PolyhedralDistanceVector
computeIslBackedDistanceFromRelationText(llvm::StringRef relationText,
                                         PolyhedralDistanceSource source) {
  PolyhedralDistanceVector unavailable;
  unavailable.source = PolyhedralDistanceSource::Unavailable;
  unavailable.summary = "failed to parse dependence relation as ISL map";
  unavailable.hasUnknown = true;

  if (!relationNonEmpty(relationText))
    return unavailable;

  isl_ctx *ctx = isl_ctx_alloc();
  if (!ctx)
    return unavailable;

  isl_map *map = isl_map_read_from_str(ctx, relationText.str().c_str());
  if (!map) {
    isl_ctx_free(ctx);
    return unavailable;
  }

  PolyhedralDistanceVector result = computeIslBackedDistanceFromMap(map, source);
  isl_map_free(map);
  isl_ctx_free(ctx);
  if (result.hasUnknown && result.components.empty())
    return unavailable;
  return result;
}

#endif // STREAMHLS_ENABLE_POLYHEDRAL

} // namespace

#if STREAMHLS_ENABLE_POLYHEDRAL
PolyhedralDistanceVector mlir::streamhls::polyhedral::computeDependenceDistanceFromMap(
    isl_map *map) {
  return computeIslBackedDistanceFromMap(map, PolyhedralDistanceSource::Isl);
}
#endif

PolyhedralDistanceVector mlir::streamhls::polyhedral::computeDependenceDistanceVector(
    llvm::StringRef relationText) {
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (relationNonEmpty(relationText)) {
    PolyhedralDistanceVector islResult = computeIslBackedDistanceFromRelationText(
        relationText, PolyhedralDistanceSource::IslReparsed);
    if (islResult.source != PolyhedralDistanceSource::Unavailable &&
        !islResult.components.empty())
      return islResult;
  }
#endif
  return summarizeDependenceDistanceTextFallback(relationText);
}
