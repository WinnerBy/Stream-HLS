#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

const char *polyhedral::stringifyAccessKind(AccessKind kind) {
  switch (kind) {
  case AccessKind::Read:
    return "read";
  case AccessKind::MustWrite:
    return "must-write";
  case AccessKind::MayWrite:
    return "may-write";
  }
  return "unknown";
}

const char *polyhedral::stringifyGuardKind(GuardKind kind) {
  switch (kind) {
  case GuardKind::None:
    return "none";
  case GuardKind::AffineIf:
    return "affine-if";
  case GuardKind::Unknown:
    return "unknown";
  }
  return "unknown";
}

const char *polyhedral::stringifyGuardToDomainStatus(GuardToDomainStatus status) {
  switch (status) {
  case GuardToDomainStatus::NotGuarded:
    return "not_guarded";
  case GuardToDomainStatus::Converted:
    return "converted";
  case GuardToDomainStatus::UnsupportedNonAffine:
    return "unsupported_non_affine";
  case GuardToDomainStatus::OperandMappingFailed:
    return "operand_mapping_failed";
  case GuardToDomainStatus::LocalOrFloordivUnsupported:
    return "local_or_floordiv_unsupported";
  case GuardToDomainStatus::RelationUnavailable:
    return "relation_unavailable";
  case GuardToDomainStatus::Unknown:
    return "unknown";
  }
  return "unknown";
}
