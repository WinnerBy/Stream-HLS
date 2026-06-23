#include "streamhls/Analysis/Polyhedral/IslConversion.h"

#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/raw_ostream.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/ctx.h"
#include "isl/flow.h"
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

static void collectSymbolNames(const affine::FlatAffineValueConstraints &cst,
                               llvm::SmallVectorImpl<std::string> &names) {
  names.clear();
  for (unsigned i = 0; i < cst.getNumSymbolVars(); ++i)
    names.push_back("p" + std::to_string(i));
}

static std::string localsUnsupportedReason(
    const affine::FlatAffineValueConstraints &cst) {
  return "local/floordiv dims not supported: numLocals=" +
         std::to_string(cst.getNumLocalVars());
}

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

/// MLIR FlatAffineRelation stores dim vars as [domain | range]. ISL expects map
/// constraint columns as [range | domain | div | param | const] when using
/// isl_dim_out, isl_dim_in, isl_dim_div, isl_dim_param, isl_dim_cst.
static isl_mat *createIslMapConstraintRows(
    isl_ctx *ctx, const affine::FlatAffineRelation &relation, bool isEq) {
  unsigned numRows =
      isEq ? relation.getNumEqualities() : relation.getNumInequalities();
  unsigned numDomain = relation.getNumDomainDims();
  unsigned numRange = relation.getNumRangeDims();
  unsigned numSymbolIds = relation.getNumSymbolVars();
  unsigned numLocalIds = relation.getNumLocalVars();
  unsigned numCols =
      numRange + numDomain + numLocalIds + numSymbolIds + 1;

  isl_mat *mat = isl_mat_alloc(ctx, numRows, numCols);
  for (unsigned i = 0; i < numRows; i++) {
    auto row = isEq ? relation.getEquality(i) : relation.getInequality(i);

    for (unsigned j = 0; j < numRange; j++)
      mat = isl_mat_set_element_si(
          mat, i, j, static_cast<int64_t>(row[numDomain + j]));
    for (unsigned j = 0; j < numDomain; j++)
      mat = isl_mat_set_element_si(
          mat, i, numRange + j, static_cast<int64_t>(row[j]));
    for (unsigned j = 0; j < numLocalIds; j++)
      mat = isl_mat_set_element_si(
          mat, i, numRange + numDomain + j,
          static_cast<int64_t>(row[numDomain + numRange + numSymbolIds + j]));
    for (unsigned j = 0; j < numSymbolIds; j++)
      mat = isl_mat_set_element_si(
          mat, i, numRange + numDomain + numLocalIds + j,
          static_cast<int64_t>(row[numDomain + numRange + j]));
    mat = isl_mat_set_element_si(mat, i, numCols - 1,
                                 static_cast<int64_t>(row[row.size() - 1]));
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

static bool isParsableSetOrMap(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static UnionBuildResult buildUnionSetsImpl(llvm::ArrayRef<std::string> setTexts,
                                           IslCtxOwner &ctxOwner) {
  UnionBuildResult build;
  if (setTexts.empty()) {
    build.result.text = unavailableIslText("no sets");
    return build;
  }

  isl_ctx *ctx = ctxOwner.get();
  isl_union_set *unionSet = isl_union_set_empty(isl_space_alloc(ctx, 0, 0, 0));

  for (llvm::StringRef text : setTexts) {
    if (!isParsableSetOrMap(text)) {
      ++build.skipped;
      build.skippedReasons.push_back(
          std::string("skipped unavailable domain: ") + text.str());
      continue;
    }
    isl_set *set = isl_set_read_from_str(ctx, text.str().c_str());
    if (!set) {
      ++build.skipped;
      build.skippedReasons.push_back(
          std::string("isl_set_read_from_str failed: ") + text.str());
      continue;
    }
    unionSet = isl_union_set_add_set(unionSet, set);
    ++build.entries;
  }

  if (build.entries == 0) {
    isl_union_set_free(unionSet);
    build.result.text = unavailableIslText("no parsable domain sets");
    build.skipped = setTexts.size();
    return build;
  }

  build.result.text = islObjectToString(unionSet, isl_union_set_to_str);
  build.result.parsed = validateIslUnionSetString(build.result.text).parsed;
  isl_union_set_free(unionSet);
  return build;
}

static UnionBuildResult buildUnionMapsImpl(llvm::ArrayRef<std::string> mapTexts,
                                           IslCtxOwner &ctxOwner) {
  UnionBuildResult build;
  if (mapTexts.empty()) {
    build.result.text = unavailableIslText("no maps");
    return build;
  }

  isl_ctx *ctx = ctxOwner.get();
  isl_union_map *unionMap = isl_union_map_empty(isl_space_alloc(ctx, 0, 0, 0));

  for (llvm::StringRef text : mapTexts) {
    if (!isParsableSetOrMap(text)) {
      ++build.skipped;
      build.skippedReasons.push_back(
          std::string("skipped unavailable map: ") + text.str());
      continue;
    }
    isl_map *map = isl_map_read_from_str(ctx, text.str().c_str());
    if (!map) {
      ++build.skipped;
      build.skippedReasons.push_back(
          std::string("isl_map_read_from_str failed: ") + text.str());
      continue;
    }
    unionMap = isl_union_map_add_map(unionMap, map);
    ++build.entries;
  }

  if (build.entries == 0) {
    isl_union_map_free(unionMap);
    build.result.text = unavailableIslText("no parsable maps");
    build.skipped = mapTexts.size();
    return build;
  }

  build.result.text = islObjectToString(unionMap, isl_union_map_to_str);
  build.result.parsed = validateIslUnionMapString(build.result.text).parsed;
  build.liveUnionMap = OwnedIslUnionMap(unionMap);
  return build;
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

IslConversionResult polyhedral::validateIslUnionSetString(llvm::StringRef islText) {
  IslConversionResult result;
  result.text = islText.str();
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (islText.empty())
    return result;
  IslCtxGuard guard;
  isl_union_set *uset =
      isl_union_set_read_from_str(guard.ctx, islText.str().c_str());
  if (!uset) {
    result.parseError = "isl_union_set_read_from_str failed";
    return result;
  }
  result.parsed = true;
  isl_union_set_free(uset);
#else
  result.parseError = "STREAMHLS_ENABLE_POLYHEDRAL=OFF";
#endif
  return result;
}

IslConversionResult polyhedral::validateIslUnionMapString(llvm::StringRef islText) {
  IslConversionResult result;
  result.text = islText.str();
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (islText.empty())
    return result;
  IslCtxGuard guard;
  isl_union_map *umap =
      isl_union_map_read_from_str(guard.ctx, islText.str().c_str());
  if (!umap) {
    result.parseError = "isl_union_map_read_from_str failed";
    return result;
  }
  result.parsed = true;
  isl_union_map_free(umap);
#else
  result.parseError = "STREAMHLS_ENABLE_POLYHEDRAL=OFF";
#endif
  return result;
}

IslConversionResult polyhedral::convertConstraintsToIslSet(
    const affine::FlatAffineValueConstraints &cst, llvm::StringRef tupleName,
    IslCtxOwner &ctxOwner) {
  IslConversionResult result;
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (cst.isEmpty()) {
    result.text = unavailableIslText("empty domain");
    return result;
  }
  if (cst.getNumLocalVars() > 0) {
    result.text = unavailableIslText(localsUnsupportedReason(cst));
    return result;
  }

  collectSymbolNames(cst, result.symbolNames);
  isl_ctx *ctx = ctxOwner.get();
  isl_mat *eqMat = createConstraintRows(ctx, cst, /*isEq=*/true);
  isl_mat *ineqMat = createConstraintRows(ctx, cst, /*isEq=*/false);
  isl_space *space = setupSetSpace(ctx, cst, tupleName);
  isl_basic_set *bset = isl_basic_set_from_constraint_matrices(
      space, eqMat, ineqMat, isl_dim_set, isl_dim_div, isl_dim_param,
      isl_dim_cst);
  if (!bset) {
    isl_mat_free(eqMat);
    isl_mat_free(ineqMat);
    result.text =
        unavailableIslText("isl_basic_set_from_constraint_matrices failed");
    return result;
  }
  isl_set *set = isl_set_from_basic_set(bset);
  result.text = islObjectToString(set, isl_set_to_str);
  result.parsed = set != nullptr;
  if (result.parsed)
    result.parsed = validateIslString(result.text).parsed;
  if (!result.parsed && result.parseError.empty())
    result.parseError = "isl_set parse validation failed";
  isl_set_free(set);
#else
  result.text = unavailableIslText("STREAMHLS_ENABLE_POLYHEDRAL=OFF");
#endif
  return result;
}

IslConversionResult polyhedral::convertRelationToIslMap(
    const affine::FlatAffineRelation &relation, llvm::StringRef inTupleName,
    llvm::StringRef outTupleName, IslCtxOwner &ctxOwner,
    llvm::StringRef unsupportedReason) {
  IslConversionResult result;
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (!unsupportedReason.empty()) {
    result.text = unavailableIslText(unsupportedReason);
    return result;
  }
  if (relation.isEmpty()) {
    result.text = unavailableIslText("empty relation");
    return result;
  }
  if (relation.getNumLocalVars() > 0) {
    result.text = unavailableIslText(localsUnsupportedReason(relation));
    return result;
  }

  collectSymbolNames(relation, result.symbolNames);
  unsigned numInDims = relation.getNumDomainDims();
  unsigned numOutDims = relation.getNumRangeDims();
  isl_ctx *ctx = ctxOwner.get();
  isl_mat *eqMat = createIslMapConstraintRows(ctx, relation, /*isEq=*/true);
  isl_mat *ineqMat = createIslMapConstraintRows(ctx, relation, /*isEq=*/false);
  isl_space *space = setupMapSpace(ctx, relation, numInDims, numOutDims,
                                   inTupleName, outTupleName);
  isl_basic_map *bmap = isl_basic_map_from_constraint_matrices(
      space, eqMat, ineqMat, isl_dim_out, isl_dim_in, isl_dim_div,
      isl_dim_param, isl_dim_cst);
  if (!bmap) {
    isl_mat_free(eqMat);
    isl_mat_free(ineqMat);
    if (relation.getNumSymbolVars() > 0 && relation.getNumInequalities() > 0)
      result.text = unavailableIslText(
          "affine.if guard contains symbols/local dims not supported");
    else
      result.text =
          unavailableIslText("isl_basic_map_from_constraint_matrices failed");
    return result;
  }
  isl_map *map = isl_map_from_basic_map(bmap);
  result.text = islObjectToString(map, isl_map_to_str);
  result.parsed = map != nullptr;
  if (result.parsed)
    result.parsed = validateIslString(result.text).parsed;
  if (!result.parsed && result.parseError.empty())
    result.parseError = "isl_map parse validation failed";
  isl_map_free(map);
#else
  result.text = unavailableIslText("STREAMHLS_ENABLE_POLYHEDRAL=OFF");
#endif
  return result;
}

IslConversionResult polyhedral::buildScheduleIslMap(
    llvm::StringRef stmtTupleName, llvm::ArrayRef<std::string> dimNames,
    unsigned lexicalOrder, IslCtxOwner &ctxOwner) {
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
  (void)ctxOwner;
  auto validated = validateIslString(result.text);
  result.parsed = validated.parsed;
  result.parseError = validated.parseError;
  if (!result.parsed && result.parseError.empty())
    result.parseError = "schedule map parse failed";
  return result;
}

UnionBuildResult polyhedral::unionIslSets(llvm::ArrayRef<std::string> setTexts,
                                          IslCtxOwner &ctxOwner) {
#if STREAMHLS_ENABLE_POLYHEDRAL
  return buildUnionSetsImpl(setTexts, ctxOwner);
#else
  UnionBuildResult build;
  build.result.text = unavailableIslText("STREAMHLS_ENABLE_POLYHEDRAL=OFF");
  return build;
#endif
}

UnionBuildResult polyhedral::unionIslMaps(llvm::ArrayRef<std::string> mapTexts,
                                          IslCtxOwner &ctxOwner) {
#if STREAMHLS_ENABLE_POLYHEDRAL
  return buildUnionMapsImpl(mapTexts, ctxOwner);
#else
  UnionBuildResult build;
  build.result.text = unavailableIslText("STREAMHLS_ENABLE_POLYHEDRAL=OFF");
  return build;
#endif
}

std::string polyhedral::computeFlowSmoke(llvm::StringRef readUnionText,
                                         llvm::StringRef writeUnionText,
                                         IslCtxOwner &ctxOwner) {
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (readUnionText.empty() || writeUnionText.empty() ||
      readUnionText.starts_with("<unavailable") ||
      writeUnionText.starts_with("<unavailable"))
    return "unavailable";

  isl_ctx *ctx = ctxOwner.get();
  isl_union_map *readMap =
      isl_union_map_read_from_str(ctx, readUnionText.str().c_str());
  isl_union_map *writeMap =
      isl_union_map_read_from_str(ctx, writeUnionText.str().c_str());
  if (!readMap || !writeMap) {
    if (readMap)
      isl_union_map_free(readMap);
    if (writeMap)
      isl_union_map_free(writeMap);
    return "unavailable";
  }

  isl_union_access_info *accessInfo =
      isl_union_access_info_from_sink(isl_union_map_copy(writeMap));
  accessInfo =
      isl_union_access_info_set_must_source(accessInfo, isl_union_map_copy(readMap));
  isl_union_flow *flow = isl_union_access_info_compute_flow(accessInfo);
  if (!flow) {
    isl_union_map_free(readMap);
    isl_union_map_free(writeMap);
    return "unavailable";
  }

  isl_union_map *maySource = isl_union_flow_get_may_dependence(flow);
  bool hasFlow = maySource && !isl_union_map_is_empty(maySource);
  if (maySource)
    isl_union_map_free(maySource);
  isl_union_flow_free(flow);
  isl_union_map_free(readMap);
  isl_union_map_free(writeMap);
  return hasFlow ? "succeeded" : "empty";
#else
  return "unavailable";
#endif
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

bool polyhedral::validateAccessRelationIslMap(llvm::StringRef islText,
                                              unsigned expectedMemrefRank) {
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (islText.empty() || islText.starts_with("<unavailable"))
    return false;
  IslCtxGuard guard;
  isl_map *map = isl_map_read_from_str(guard.ctx, islText.str().c_str());
  if (!map)
    return false;
  int outDims = isl_map_dim(map, isl_dim_out);
  bool ok = outDims >= 0 &&
            static_cast<unsigned>(outDims) == expectedMemrefRank;
  isl_map_free(map);
  return ok;
#else
  (void)islText;
  (void)expectedMemrefRank;
  return false;
#endif
}
