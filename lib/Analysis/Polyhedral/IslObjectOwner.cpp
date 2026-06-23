#include "streamhls/Analysis/Polyhedral/IslObjectOwner.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"

#include <cstdlib>

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/map.h"
#include "isl/set.h"
#include "isl/union_map.h"
#endif

using namespace mlir::streamhls::polyhedral;

#if STREAMHLS_ENABLE_POLYHEDRAL

namespace {

static std::string islMapToOwnedString(isl_map *map) {
  if (!map)
    return unavailableIslText("null map");
  char *cstr = isl_map_to_str(map);
  std::string result = cstr ? cstr : unavailableIslText("isl_map_to_str failed");
  free(cstr);
  return result;
}

static std::string islSetToOwnedString(isl_set *set) {
  if (!set)
    return unavailableIslText("null set");
  char *cstr = isl_set_to_str(set);
  std::string result = cstr ? cstr : unavailableIslText("isl_set_to_str failed");
  free(cstr);
  return result;
}

static std::string islUnionMapToOwnedString(isl_union_map *map) {
  if (!map)
    return unavailableIslText("null union map");
  char *cstr = isl_union_map_to_str(map);
  std::string result =
      cstr ? cstr : unavailableIslText("isl_union_map_to_str failed");
  free(cstr);
  return result;
}

} // namespace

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

isl_map *OwnedIslMap::copy() const {
  return map ? isl_map_copy(map) : nullptr;
}

std::string OwnedIslMap::toString() const { return islMapToOwnedString(map); }

OwnedIslSet::OwnedIslSet(isl_set *set) : set(set) {}

OwnedIslSet::OwnedIslSet(OwnedIslSet &&other) noexcept : set(other.set) {
  other.set = nullptr;
}

OwnedIslSet &OwnedIslSet::operator=(OwnedIslSet &&other) noexcept {
  if (this != &other) {
    if (set)
      isl_set_free(set);
    set = other.set;
    other.set = nullptr;
  }
  return *this;
}

OwnedIslSet::~OwnedIslSet() {
  if (set)
    isl_set_free(set);
}

isl_set *OwnedIslSet::copy() const {
  return set ? isl_set_copy(set) : nullptr;
}

std::string OwnedIslSet::toString() const { return islSetToOwnedString(set); }

OwnedIslUnionMap::OwnedIslUnionMap(isl_union_map *unionMap)
    : unionMap(unionMap) {}

OwnedIslUnionMap::OwnedIslUnionMap(OwnedIslUnionMap &&other) noexcept
    : unionMap(other.unionMap) {
  other.unionMap = nullptr;
}

OwnedIslUnionMap &OwnedIslUnionMap::operator=(OwnedIslUnionMap &&other) noexcept {
  if (this != &other) {
    if (unionMap)
      isl_union_map_free(unionMap);
    unionMap = other.unionMap;
    other.unionMap = nullptr;
  }
  return *this;
}

OwnedIslUnionMap::~OwnedIslUnionMap() {
  if (unionMap)
    isl_union_map_free(unionMap);
}

isl_union_map *OwnedIslUnionMap::copy() const {
  return unionMap ? isl_union_map_copy(unionMap) : nullptr;
}

std::string OwnedIslUnionMap::toString() const {
  return islUnionMapToOwnedString(unionMap);
}

#endif // STREAMHLS_ENABLE_POLYHEDRAL
