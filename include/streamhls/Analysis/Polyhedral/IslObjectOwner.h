#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_OBJECT_OWNER_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_OBJECT_OWNER_H

#include <string>

#if STREAMHLS_ENABLE_POLYHEDRAL
struct isl_map;
struct isl_set;
struct isl_union_map;
#endif

namespace mlir {
namespace streamhls {
namespace polyhedral {

#if STREAMHLS_ENABLE_POLYHEDRAL

/// Owns one ISL map in the scop-local context. Move-only RAII.
class OwnedIslMap {
public:
  OwnedIslMap() = default;
  explicit OwnedIslMap(isl_map *map);
  OwnedIslMap(OwnedIslMap &&other) noexcept;
  OwnedIslMap &operator=(OwnedIslMap &&other) noexcept;
  OwnedIslMap(const OwnedIslMap &) = delete;
  OwnedIslMap &operator=(const OwnedIslMap &) = delete;
  ~OwnedIslMap();

  isl_map *get() const { return map; }
  isl_map *copy() const;
  std::string toString() const;
  bool isValid() const { return map != nullptr; }
  explicit operator bool() const { return map != nullptr; }

private:
  isl_map *map = nullptr;
};

/// Owns one ISL set in the scop-local context. Move-only RAII.
class OwnedIslSet {
public:
  OwnedIslSet() = default;
  explicit OwnedIslSet(isl_set *set);
  OwnedIslSet(OwnedIslSet &&other) noexcept;
  OwnedIslSet &operator=(OwnedIslSet &&other) noexcept;
  OwnedIslSet(const OwnedIslSet &) = delete;
  OwnedIslSet &operator=(const OwnedIslSet &) = delete;
  ~OwnedIslSet();

  isl_set *get() const { return set; }
  isl_set *copy() const;
  std::string toString() const;
  bool isValid() const { return set != nullptr; }
  explicit operator bool() const { return set != nullptr; }

private:
  isl_set *set = nullptr;
};

/// Owns one ISL union map in the scop-local context. Move-only RAII.
class OwnedIslUnionMap {
public:
  OwnedIslUnionMap() = default;
  explicit OwnedIslUnionMap(isl_union_map *unionMap);
  OwnedIslUnionMap(OwnedIslUnionMap &&other) noexcept;
  OwnedIslUnionMap &operator=(OwnedIslUnionMap &&other) noexcept;
  OwnedIslUnionMap(const OwnedIslUnionMap &) = delete;
  OwnedIslUnionMap &operator=(const OwnedIslUnionMap &) = delete;
  ~OwnedIslUnionMap();

  isl_union_map *get() const { return unionMap; }
  isl_union_map *copy() const;
  std::string toString() const;
  bool isValid() const { return unionMap != nullptr; }
  explicit operator bool() const { return unionMap != nullptr; }

private:
  isl_union_map *unionMap = nullptr;
};

#else

class OwnedIslMap {
public:
  bool isValid() const { return false; }
  explicit operator bool() const { return false; }
  std::string toString() const { return {}; }
};

class OwnedIslSet {
public:
  bool isValid() const { return false; }
  explicit operator bool() const { return false; }
  std::string toString() const { return {}; }
};

class OwnedIslUnionMap {
public:
  bool isValid() const { return false; }
  explicit operator bool() const { return false; }
  std::string toString() const { return {}; }
};

#endif

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_OBJECT_OWNER_H
