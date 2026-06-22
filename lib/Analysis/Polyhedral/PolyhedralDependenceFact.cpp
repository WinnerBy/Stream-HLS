#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceFact.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringRef.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/map.h"
#include "isl/space.h"
#include "isl/union_map.h"
#endif

#include <cstdlib>

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyDependenceFactMapStatus(
    PolyhedralDependenceFactMapStatus status) {
  switch (status) {
  case PolyhedralDependenceFactMapStatus::Available:
    return "available";
  case PolyhedralDependenceFactMapStatus::Unavailable:
    return "unavailable";
  }
  return "unavailable";
}

#if STREAMHLS_ENABLE_POLYHEDRAL

OwnedIslMap::OwnedIslMap(isl_map *map) : map(map) {}

OwnedIslMap::OwnedIslMap(OwnedIslMap &&other) noexcept : map(other.map) {
  other.map = nullptr;
}

OwnedIslMap &OwnedIslMap::operator=(OwnedIslMap &&other) noexcept {
  if (this != &other) {
    if (map)
      isl_map_free(map);
    map = other.map;
    other.map = nullptr;
  }
  return *this;
}

OwnedIslMap::~OwnedIslMap() {
  if (map)
    isl_map_free(map);
}

namespace {

static bool parseStmtTupleName(llvm::StringRef name, unsigned &stmtId) {
  if (!name.consume_front("S"))
    return false;
  return !name.getAsInteger(10, stmtId);
}

static std::string islMapToOwnedString(isl_map *map) {
  if (!map)
    return unavailableIslText("null map");
  char *cstr = isl_map_to_str(map);
  std::string result = cstr ? cstr : unavailableIslText("isl_map_to_str failed");
  free(cstr);
  return result;
}

static bool extractStmtIdsFromMap(isl_map *map, unsigned &srcStmtId,
                                  unsigned &dstStmtId) {
  isl_space *space = isl_map_get_space(map);
  if (!space)
    return false;
  const char *inName = isl_space_get_tuple_name(space, isl_dim_in);
  const char *outName = isl_space_get_tuple_name(space, isl_dim_out);
  isl_space_free(space);
  if (!inName || !outName)
    return false;
  return parseStmtTupleName(inName, srcStmtId) &&
         parseStmtTupleName(outName, dstStmtId);
}

struct FactBuildCtx {
  DependenceKind kind;
  DependenceCompleteness completeness;
  std::string provenance;
  llvm::SmallVectorImpl<PolyhedralDependenceFact> *facts;
  unsigned *nextFactId;
  llvm::DenseSet<uint64_t> *seenPairs;
};

static isl_stat collectFactFromMap(__isl_take isl_map *map, void *user) {
  auto *ctx = static_cast<FactBuildCtx *>(user);
  if (!map)
    return isl_stat_error;

  unsigned srcId = 0;
  unsigned dstId = 0;
  if (!extractStmtIdsFromMap(map, srcId, dstId)) {
    isl_map_free(map);
    return isl_stat_ok;
  }

  uint64_t pairKey = (static_cast<uint64_t>(srcId) << 32) | dstId;
  if (ctx->seenPairs->contains(pairKey)) {
    isl_map_free(map);
    return isl_stat_ok;
  }
  ctx->seenPairs->insert(pairKey);

  PolyhedralDependenceFact fact;
  fact.factId = (*ctx->nextFactId)++;
  fact.kind = ctx->kind;
  fact.srcStmtId = srcId;
  fact.dstStmtId = dstId;
  fact.completeness = ctx->completeness;
  fact.provenance = ctx->provenance;
  fact.relationText = islMapToOwnedString(map);
  fact.mapStatus = PolyhedralDependenceFactMapStatus::Available;
  fact.relationMap = OwnedIslMap(isl_map_copy(map));
  isl_map_free(map);
  ctx->facts->push_back(std::move(fact));
  return isl_stat_ok;
}

} // namespace

void mlir::streamhls::polyhedral::buildDependenceFactsFromUnionMap(
    isl_union_map *unionMap, DependenceKind kind,
    DependenceCompleteness completeness, llvm::StringRef provenance,
    llvm::SmallVectorImpl<PolyhedralDependenceFact> &facts,
    unsigned &nextFactId) {
  if (!unionMap || isl_union_map_is_empty(unionMap))
    return;

  llvm::DenseSet<uint64_t> seenPairs;
  FactBuildCtx ctx{kind,         completeness,
                   provenance.str(), &facts, &nextFactId, &seenPairs};
  isl_union_map_foreach_map(unionMap, collectFactFromMap, &ctx);
}

#endif // STREAMHLS_ENABLE_POLYHEDRAL
