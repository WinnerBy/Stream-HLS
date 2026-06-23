#include "streamhls/Analysis/Polyhedral/PolyhedralGuardDomain.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"

#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"

using namespace mlir::streamhls::polyhedral;

void mlir::streamhls::polyhedral::finalizeGuardToDomainForAccess(
    PolyhedralAccess &instance,
    const mlir::affine::FlatAffineRelation *relation, bool islParsed,
    llvm::StringRef islUnavailableReason) {
  instance.guardToDomainStatus = GuardToDomainStatus::NotGuarded;
  instance.guardToDomainReason.clear();

  if (instance.guardKind == GuardKind::None)
    return;

  if (instance.guardKind == GuardKind::Unknown) {
    instance.guardToDomainStatus = GuardToDomainStatus::UnsupportedNonAffine;
    instance.guardToDomainReason = "guard_to_domain=unsupported_non_affine";
    return;
  }

  if (!relation) {
    instance.guardToDomainStatus = GuardToDomainStatus::RelationUnavailable;
    instance.guardToDomainReason = "guard_to_domain=relation_unavailable";
    return;
  }

  if (relation->getNumLocalVars() > 0) {
    instance.guardToDomainStatus =
        GuardToDomainStatus::LocalOrFloordivUnsupported;
    instance.guardToDomainReason =
        "guard_to_domain=local_or_floordiv_unsupported";
    return;
  }

  if (!islParsed) {
    instance.guardToDomainStatus = GuardToDomainStatus::RelationUnavailable;
    if (islUnavailableReason.empty())
      instance.guardToDomainReason = "guard_to_domain=isl_conversion_failed";
    else
      instance.guardToDomainReason =
          "guard_to_domain=isl_conversion_failed; " +
          islUnavailableReason.str();
    return;
  }

  instance.guardToDomainStatus = GuardToDomainStatus::Converted;
  instance.guardToDomainReason = "guard_to_domain=converted";
}

void mlir::streamhls::polyhedral::updateScopGuardToDomainSummary(
    PolyhedralScop &scop) {
  scop.guardToDomainConvertedCount = 0;
  scop.guardToDomainFailedCount = 0;
  unsigned guardedAffineIfCount = 0;

  for (const PolyhedralAccess &instance : scop.accessInstances) {
    if (instance.guardKind == GuardKind::None)
      continue;
    if (instance.guardKind == GuardKind::AffineIf)
      ++guardedAffineIfCount;
    if (instance.guardToDomainStatus == GuardToDomainStatus::Converted)
      ++scop.guardToDomainConvertedCount;
    else
      ++scop.guardToDomainFailedCount;
  }

  scop.guardedAccessSupported =
      guardedAffineIfCount > 0 &&
      scop.guardToDomainFailedCount == 0 &&
      scop.guardToDomainConvertedCount == guardedAffineIfCount;
}

bool mlir::streamhls::polyhedral::accessGuardConverted(
    const PolyhedralAccess &access) {
  if (access.guardKind == GuardKind::None)
    return true;
  return access.guardToDomainStatus == GuardToDomainStatus::Converted;
}

bool mlir::streamhls::polyhedral::scopNodeGuardConverted(
    const PolyhedralScop &scop, llvm::ArrayRef<unsigned> stmtIds) {
  bool sawGuard = false;
  for (unsigned stmtId : stmtIds) {
    if (stmtId >= scop.statements.size())
      continue;
    for (unsigned accessId : scop.statements[stmtId].accessInstanceIds) {
      if (accessId >= scop.accessInstances.size())
        continue;
      const PolyhedralAccess &access = scop.accessInstances[accessId];
      if (access.guardKind == GuardKind::None)
        continue;
      sawGuard = true;
      if (!accessGuardConverted(access))
        return false;
    }
  }
  return sawGuard;
}
