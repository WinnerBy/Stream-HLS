#include "streamhls/Analysis/Polyhedral/PolyhedralAnalysisUtils.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "streamhls/Support/AffineMemAccess.h"

#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

std::string polyhedral::constraintsToString(
    const mlir::affine::FlatAffineValueConstraints &constraints) {
  std::string text;
  llvm::raw_string_ostream os(text);
  constraints.print(os);
  return os.str();
}

std::string polyhedral::relationToString(
    const mlir::affine::FlatAffineRelation &relation) {
  std::string text;
  llvm::raw_string_ostream os(text);
  relation.print(os);
  return os.str();
}

std::optional<std::string>
polyhedral::buildDomainTextForOp(Operation *op) {
  if (auto cst = buildDomainConstraintsForOp(op))
    return constraintsToString(*cst);
  return std::nullopt;
}

std::optional<std::string>
polyhedral::buildRelationTextForAccess(Operation *op) {
  if (auto relation = buildRelationForAccess(op))
    return relationToString(*relation);
  return std::nullopt;
}

std::optional<mlir::affine::FlatAffineValueConstraints>
polyhedral::buildDomainConstraintsForOp(Operation *op) {
  if (!op)
    return std::nullopt;
  mlir::affine::FlatAffineValueConstraints domain;
  if (failed(getOpIndexSet(op, &domain)))
    return std::nullopt;
  return domain;
}

std::optional<mlir::affine::FlatAffineRelation>
polyhedral::buildRelationForAccess(Operation *op) {
  if (!op)
    return std::nullopt;
  if (!isa<AffineReadOpInterface, AffineWriteOpInterface>(op))
    return std::nullopt;
  MemRefAccess access(op);
  mlir::affine::FlatAffineRelation relation;
  if (failed(access.getAccessRelation(relation)))
    return std::nullopt;
  return relation;
}

GuardKind polyhedral::detectGuardKind(Operation *op, func::FuncOp func) {
  for (Operation *parent = op->getParentOp(); parent && parent != func;
       parent = parent->getParentOp()) {
    if (isa<affine::AffineIfOp>(parent))
      return GuardKind::AffineIf;
    if (isa<scf::IfOp>(parent))
      return GuardKind::Unknown;
  }
  return GuardKind::None;
}

void polyhedral::collectEnclosingLoopBand(
    Operation *op, func::FuncOp func,
    SmallVectorImpl<affine::AffineForOp> &band) {
  band.clear();
  SmallVector<Operation *, 8> enclosing;
  getEnclosingAffineOps(*op, &enclosing);
  for (Operation *parent : enclosing) {
    if (auto forOp = dyn_cast<affine::AffineForOp>(parent))
      band.push_back(forOp);
  }
}

std::string polyhedral::buildScheduleText(
    const SmallVectorImpl<affine::AffineForOp> &band, unsigned lexicalOrder) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "loop-band(";
  for (auto it = band.begin(); it != band.end(); ++it) {
    if (it != band.begin())
      os << ", ";
    affine::AffineForOp forOp = *it;
    os << forOp.getInductionVar();
  }
  os << "; lexical=" << lexicalOrder << ")";
  return os.str();
}

llvm::SmallVector<std::string, 6> polyhedral::buildScheduleDimNames(
    const SmallVectorImpl<affine::AffineForOp> &band) {
  llvm::SmallVector<std::string, 6> names;
  for (unsigned i = 0; i < band.size(); ++i)
    names.push_back("d" + std::to_string(i));
  return names;
}

std::string polyhedral::buildEffectiveDomainText(const std::string &domainText,
                                                 GuardKind guardKind) {
  if (guardKind == GuardKind::None)
    return domainText;
  return domainText + "; guard=" + stringifyGuardKind(guardKind);
}
