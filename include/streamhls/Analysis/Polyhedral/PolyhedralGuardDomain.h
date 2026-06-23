#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_GUARD_DOMAIN_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_GUARD_DOMAIN_H

#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"

#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace affine {
class FlatAffineRelation;
} // namespace affine

namespace streamhls {
namespace polyhedral {

struct PolyhedralScop;

void finalizeGuardToDomainForAccess(
    PolyhedralAccess &instance,
    const mlir::affine::FlatAffineRelation *relation, bool islParsed,
    llvm::StringRef islUnavailableReason);

void updateScopGuardToDomainSummary(PolyhedralScop &scop);

bool accessGuardConverted(const PolyhedralAccess &access);

bool scopNodeGuardConverted(const PolyhedralScop &scop,
                            llvm::ArrayRef<unsigned> stmtIds);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_GUARD_DOMAIN_H
