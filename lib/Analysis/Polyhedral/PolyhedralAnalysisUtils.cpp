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

static unsigned countBlockSiblingIndex(Block *block, Operation *target) {
  unsigned idx = 0;
  for (Operation &op : *block) {
    if (&op == target)
      return idx;
    if (!op.hasTrait<OpTrait::IsTerminator>())
      ++idx;
  }
  return 0;
}

void polyhedral::populateScheduleSite(PolyhedralStmt &stmt, func::FuncOp func) {
  PolyhedralScheduleSite &site = stmt.scheduleSite;
  site.stmtId = stmt.stmtId;
  site.localOrder = stmt.lexicalOrder;
  site.loopIvNames.clear();
  site.loopDepths.clear();
  site.blockOrderPath.clear();

  for (unsigned i = 0; i < stmt.loopBand.size(); ++i) {
    site.loopDepths.push_back(i);
    std::string ivText;
    llvm::raw_string_ostream ivOs(ivText);
    ivOs << stmt.loopBand[i].getInductionVar();
    site.loopIvNames.push_back(ivOs.str());
  }

  if (stmt.anchor && stmt.block) {
    site.blockOrderPath.push_back(countBlockSiblingIndex(stmt.block, stmt.anchor));
    Block *block = stmt.block;
    Operation *parent = block->getParentOp();
    while (parent && parent != func.getOperation()) {
      if (auto forOp = dyn_cast<affine::AffineForOp>(parent)) {
        Block *parentBlock = forOp->getBlock();
        site.blockOrderPath.insert(
            site.blockOrderPath.begin(),
            countBlockSiblingIndex(parentBlock, forOp.getOperation()));
        parent = parentBlock->getParentOp();
      } else {
        if (auto *region = parent->getParentRegion())
          parent = region->getParentOp();
        else
          break;
      }
    }
  }

  switch (stmt.kind) {
  case StatementKind::WriteRooted:
    site.scheduleSiteClass = "leaf_store";
    break;
  case StatementKind::AffineBlock:
    site.scheduleSiteClass = "affine_block";
    break;
  case StatementKind::AccessCentric:
    site.scheduleSiteClass = "access_centric";
    break;
  default:
    site.scheduleSiteClass = stringifyStatementKind(stmt.kind);
    break;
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
