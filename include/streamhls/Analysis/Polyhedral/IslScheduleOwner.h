#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_SCHEDULE_OWNER_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_SCHEDULE_OWNER_H

#include <string>

#if STREAMHLS_ENABLE_POLYHEDRAL
struct isl_schedule;
#endif

namespace mlir {
namespace streamhls {
namespace polyhedral {

#if STREAMHLS_ENABLE_POLYHEDRAL
/// Owns one ISL schedule in the scop-local context. Move-only RAII.
class OwnedIslSchedule {
public:
  OwnedIslSchedule() = default;
  explicit OwnedIslSchedule(isl_schedule *schedule);
  OwnedIslSchedule(OwnedIslSchedule &&other) noexcept;
  OwnedIslSchedule &operator=(OwnedIslSchedule &&other) noexcept;
  OwnedIslSchedule(const OwnedIslSchedule &) = delete;
  OwnedIslSchedule &operator=(const OwnedIslSchedule &) = delete;
  ~OwnedIslSchedule();

  isl_schedule *get() const { return schedule; }
  isl_schedule *copy() const;
  std::string toString() const;
  explicit operator bool() const { return schedule != nullptr; }

private:
  isl_schedule *schedule = nullptr;
};
#else
class OwnedIslSchedule {
public:
  explicit operator bool() const { return false; }
  std::string toString() const { return {}; }
};
#endif

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_SCHEDULE_OWNER_H
