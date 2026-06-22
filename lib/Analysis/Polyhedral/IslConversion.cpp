#include "streamhls/Analysis/Polyhedral/IslConversion.h"

#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/raw_ostream.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/ctx.h"
#include "isl/id.h"
#include "isl/map.h"
#include "isl/mat.h"
#include "isl/set.h"
#include "isl/space.h"
#include "isl/union_map.h"
#include "isl/union_set.h"
#endif

#include <cstdlib>

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

namespace {

#if STREAMHLS_ENABLE_POLYHEDRAL
struct IslCtxGuard {
  isl_ctx *ctx = isl_ctx_alloc();
  ~IslCtxGuard() {
    if (ctx)
      isl_ctx_free(ctx);
  }
};

static isl_mat *createConstraintRows(isl_ctx *ctx,
                                       const affine::FlatAffineValueConstraints &cst,
                                       bool isEq) {
  unsigned numRows =
      isEq ? cst.getNumEqualities() : cst.getNumInequalities();
  unsigned numDimIds = cst.getNumDimVars();
  unsigned numLocalIds = cst.getNumLocalVars();
  unsigned numSymbolIds = cst.getNumSymbolVars();
  unsigned numCols = cst.getNumCols();

  isl_mat *mat = isl_mat_alloc(ctx, numRows, numCols);
  for (unsigned i = 0; i < numRows; i++) {
    auto row = isEq ? cst.getEquality(i) : cst.getInequality(i);
    for (unsigned j = 0; j < numDimIds; j++)
      mat = isl_mat_set_element_si(mat, i, j, static_cast<int64_t>(row[j]));
    for (unsigned j = 0; j < numLocalIds; j++)
      mat = isl_mat_set_element_si(
          mat, i, j + numDimIds,
          static_cast<int64_t>(row[j + numDimIds + numSymbolIds]));
    for (unsigned j = 0; j < numSymbolIds; j++)
      mat = isl_mat_set_element_si(
          mat, i, j + numDimIds + numLocalIds,
          static_cast<int64_t>(row[j + numDimIds]));
    mat = isl_mat_set_element_si(mat, i, numCols - 1,
                                 static_cast<int64_t>(row[numCols - 1]));
  }
  return mat;
}

static isl_space *setupSetSpace(isl_ctx *ctx,
                                const affine::FlatAffineValueConstraints &cst,
                                llvm::StringRef tupleName) {
  isl_space *space =
      isl_space_set_alloc(ctx, cst.getNumSymbolVars(), cst.getNumDimVars());
  return isl_space_set_tuple_name(space, isl_dim_set, tupleName.str().c_str());
}

static isl_space *setupMapSpace(isl_ctx *ctx,
                                const affine::FlatAffineValueConstraints &cst,
                                unsigned numInDims, unsigned numOutDims,
                                llvm::StringRef inTupleName,
                                llvm::StringRef outTupleName) {
  isl_space *space =
      isl_space_alloc(ctx, cst.getNumSymbolVars(), numInDims, numOutDims);
  space = isl_space_set_tuple_name(space, isl_dim_in, inTupleName.str().c_str());
  return isl_space_set_tuple_name(space, isl_dim_out, outTupleName.str().c_str());
}

template <typename Obj, typename ToStrFn>
static std::string islObjectToString(Obj *obj, ToStrFn toStr) {
  char *cstr = toStr(obj);
  std::string result = cstr ? cstr : "<failed>";
  free(cstr);
  return result;
}
#endif

} // namespace

std::string polyhedral::unavailableIslText(llvm::StringRef reason) {
  return "<unavailable: " + reason.str() + ">";
}

std::string polyhedral::getISLSmokeString() {
#if STREAMHLS_ENABLE_POLYHEDRAL
  IslCtxGuard guard;
  isl_set *set = isl_set_read_from_str(guard.ctx, "{ [i] : 0 <= i < 4 }");
  std::string result = islObjectToString(set, isl_set_to_str);
  isl_set_free(set);
  return result;
#else
  return unavailableIslText("STREAMHLS_ENABLE_POLYHEDRAL=OFF");
#endif
}

IslConversionResult polyhedral::validateIslString(llvm::StringRef islText) {
  IslConversionResult result;
  result.text = islText.str();
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (islText.empty())
    return result;
  IslCtxGuard guard;
  if (islText.contains("->")) {
    isl_map *map = isl_map_read_from_str(guard.ctx, islText.str().c_str());
    if (!map) {
      result.parseError = "isl_map_read_from_str failed";
      return result;
    }
    result.parsed = true;
    isl_map_free(map);
    return result;
  }
  isl_set *set = isl_set_read_from_str(guard.ctx, islText.str().c_str());
  if (!set) {
    result.parseError = "isl_set_read_from_str failed";
    return result;
  }
  result.parsed = true;
  isl_set_free(set);
#else
  result.parseError = "STREAMHLS_ENABLE_POLYHEDRAL=OFF";
#endif
  return result;
}

IslConversionResult polyhedral::convertConstraintsToIslSet(
    const affine::FlatAffineValueConstraints &cst, llvm::StringRef tupleName) {
  IslConversionResult result;
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (cst.isEmpty()) {
    result.text = unavailableIslText("empty domain");
    return result;
  }
  if (cst.getNumLocalVars() > 0) {
    result.text = unavailableIslText("local variables not supported yet");
    return result;
  }
  if (cst.getNumSymbolVars() > 0) {
    result.text = unavailableIslText("symbol parameters not supported yet");
    return result;
  }
  IslCtxGuard guard;
  isl_mat *eqMat = createConstraintRows(guard.ctx, cst, /*isEq=*/true);
  isl_mat *ineqMat = createConstraintRows(guard.ctx, cst, /*isEq=*/false);
  isl_space *space = setupSetSpace(guard.ctx, cst, tupleName);
  isl_basic_set *bset = isl_basic_set_from_constraint_matrices(
      space, eqMat, ineqMat, isl_dim_set, isl_dim_div, isl_dim_param,
      isl_dim_cst);
  if (!bset) {
    isl_mat_free(eqMat);
    isl_mat_free(ineqMat);
    result.text = unavailableIslText("isl_basic_set_from_constraint_matrices failed");
    return result;
  }
  isl_set *set = isl_set_from_basic_set(bset);
  result.text = islObjectToString(set, isl_set_to_str);
  result.parsed = set != nullptr;
  isl_set_free(set);
#else
  result.text = unavailableIslText("STREAMHLS_ENABLE_POLYHEDRAL=OFF");
#endif
  return result;
}

IslConversionResult polyhedral::convertRelationToIslMap(
    const affine::FlatAffineRelation &relation, llvm::StringRef inTupleName,
    llvm::StringRef outTupleName) {
  IslConversionResult result;
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (relation.isEmpty()) {
    result.text = unavailableIslText("empty relation");
    return result;
  }
  if (relation.getNumLocalVars() > 0) {
    result.text = unavailableIslText("local variables not supported yet");
    return result;
  }
  if (relation.getNumSymbolVars() > 0) {
    result.text = unavailableIslText("symbol parameters not supported yet");
    return result;
  }
  if (relation.getNumInequalities() > 0) {
    result.text = unavailableIslText("relation inequalities not supported yet");
    return result;
  }
  unsigned numInDims = relation.getNumDomainDims();
  unsigned numOutDims = relation.getNumRangeDims();
  IslCtxGuard guard;
  isl_mat *eqMat = createConstraintRows(guard.ctx, relation, /*isEq=*/true);
  isl_mat *ineqMat = createConstraintRows(guard.ctx, relation, /*isEq=*/false);
  isl_space *space =
      setupMapSpace(guard.ctx, relation, numInDims, numOutDims, inTupleName, outTupleName);
  isl_basic_map *bmap = isl_basic_map_from_constraint_matrices(
      space, eqMat, ineqMat, isl_dim_out, isl_dim_in, isl_dim_div,
      isl_dim_param, isl_dim_cst);
  if (!bmap) {
    isl_mat_free(eqMat);
    isl_mat_free(ineqMat);
    result.text = unavailableIslText("isl_basic_map_from_constraint_matrices failed");
    return result;
  }
  isl_map *map = isl_map_from_basic_map(bmap);
  result.text = islObjectToString(map, isl_map_to_str);
  result.parsed = map != nullptr;
  isl_map_free(map);
#else
  result.text = unavailableIslText("STREAMHLS_ENABLE_POLYHEDRAL=OFF");
#endif
  return result;
}

IslConversionResult polyhedral::buildScheduleIslMap(
    llvm::StringRef stmtTupleName, llvm::ArrayRef<std::string> dimNames,
    unsigned lexicalOrder) {
  IslConversionResult result;
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "{ " << stmtTupleName << "[";
  for (auto it = dimNames.begin(); it != dimNames.end(); ++it) {
    if (it != dimNames.begin())
      os << ", ";
    os << *it;
  }
  os << "] -> [";
  for (auto it = dimNames.begin(); it != dimNames.end(); ++it) {
    if (it != dimNames.begin())
      os << ", ";
    os << *it;
  }
  if (!dimNames.empty())
    os << ", ";
  os << lexicalOrder << "] }";
  result.text = os.str();
  auto validated = validateIslString(result.text);
  result.parsed = validated.parsed;
  result.parseError = validated.parseError;
  if (!result.parsed && result.parseError.empty())
    result.parseError = "schedule map parse failed";
  return result;
}

IslConversionResult polyhedral::unionIslSets(llvm::ArrayRef<std::string> setTexts) {
  IslConversionResult result;
  if (setTexts.empty()) {
    result.text = unavailableIslText("no sets");
    return result;
  }

  std::string joined;
  for (llvm::StringRef text : setTexts) {
    if (text.empty() || text.starts_with("<unavailable"))
      continue;
    if (!joined.empty())
      joined += "; ";
    joined += text.str();
  }
  if (joined.empty()) {
    result.text = unavailableIslText("no parsable domain sets");
    return result;
  }

#if STREAMHLS_ENABLE_POLYHEDRAL
  if (setTexts.size() == 1) {
    result.text = joined;
    result.parsed = validateIslString(joined).parsed;
    return result;
  }
  // MVP: join set strings textually; full isl_union_set merge is deferred.
  result.text = joined;
  result.parsed = false;
  result.parseError = "multi-set textual union (isl_union_set merge deferred)";
#else
  result.text = joined;
#endif
  return result;
}

IslConversionResult polyhedral::unionIslMaps(llvm::ArrayRef<std::string> mapTexts) {
  IslConversionResult result;
  if (mapTexts.empty()) {
    result.text = unavailableIslText("no maps");
    return result;
  }

  std::string joined;
  for (llvm::StringRef text : mapTexts) {
    if (text.empty() || text.starts_with("<unavailable"))
      continue;
    if (!joined.empty())
      joined += "; ";
    joined += text.str();
  }
  if (joined.empty()) {
    result.text = unavailableIslText("no parsable maps");
    return result;
  }

#if STREAMHLS_ENABLE_POLYHEDRAL
  if (mapTexts.size() == 1) {
    result.text = joined;
    result.parsed = validateIslString(joined).parsed;
    return result;
  }
  // MVP: join map strings textually; full isl_union_map merge is deferred.
  result.text = joined;
  result.parsed = false;
  result.parseError = "multi-map textual union (isl_union_map merge deferred)";
#else
  result.text = joined;
#endif
  return result;
}

std::optional<std::string>
polyhedral::convertSimpleDomainToIslString(llvm::StringRef domainText) {
  (void)domainText;
  return std::nullopt;
}

std::optional<std::string> polyhedral::convertSimpleAccessRelationToIslString(
    llvm::StringRef relationText) {
  return tryConvertRelationToIsl(relationText);
}

std::optional<std::string>
polyhedral::tryConvertRelationToIsl(llvm::StringRef relationText) {
  if (relationText.empty() || relationText.starts_with("<unavailable"))
    return std::nullopt;
  auto validated = validateIslString(relationText);
  if (validated.parsed)
    return validated.text;
  return std::nullopt;
}
