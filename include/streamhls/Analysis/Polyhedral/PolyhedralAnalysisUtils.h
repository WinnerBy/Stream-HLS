#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ANALYSIS_UTILS_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ANALYSIS_UTILS_H

#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <string>

namespace mlir {
class Operation;
namespace streamhls {
namespace polyhedral {

std::string constraintsToString(
    const mlir::affine::FlatAffineValueConstraints &constraints);
std::string relationToString(const mlir::affine::FlatAffineRelation &relation);

std::optional<std::string> buildDomainTextForOp(Operation *op);
std::optional<std::string> buildRelationTextForAccess(Operation *op);

GuardKind detectGuardKind(Operation *op, func::FuncOp func);

void collectEnclosingLoopBand(Operation *op, func::FuncOp func,
                              SmallVectorImpl<affine::AffineForOp> &band);

void populateScheduleSite(PolyhedralStmt &stmt, func::FuncOp func);

std::string buildScheduleText(const SmallVectorImpl<affine::AffineForOp> &band,
                              unsigned lexicalOrder);

llvm::SmallVector<std::string, 6>
buildScheduleDimNames(const SmallVectorImpl<affine::AffineForOp> &band);

std::string buildEffectiveDomainText(const std::string &domainText,
                                     GuardKind guardKind);

std::optional<mlir::affine::FlatAffineValueConstraints>
buildDomainConstraintsForOp(Operation *op);

std::optional<mlir::affine::FlatAffineRelation>
buildRelationForAccess(Operation *op);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ANALYSIS_UTILS_H
