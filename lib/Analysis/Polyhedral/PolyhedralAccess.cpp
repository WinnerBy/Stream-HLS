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
