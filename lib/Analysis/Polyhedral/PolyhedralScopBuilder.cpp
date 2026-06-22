#include "streamhls/Analysis/Polyhedral/PolyhedralScopBuilder.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

namespace {

static std::string printAffineMap(AffineMap map) {
  std::string text;
  llvm::raw_string_ostream os(text);
  map.print(os);
  return os.str();
}

static bool hasEnclosingAffineIf(Operation *op, func::FuncOp func) {
  for (Operation *parent = op->getParentOp(); parent && parent != func;
       parent = parent->getParentOp()) {
    if (isa<affine::AffineIfOp>(parent))
      return true;
  }
  return false;
}

static unsigned countEnclosingAffineFors(Operation *op, func::FuncOp func) {
  unsigned count = 0;
  for (Operation *parent = op->getParentOp(); parent && parent != func;
       parent = parent->getParentOp()) {
    if (isa<affine::AffineForOp>(parent))
      ++count;
  }
  return count;
}

static std::string buildDomainText(Operation *op, func::FuncOp func) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "synthetic-domain(enclosing=[";
  bool first = true;
  for (Operation *parent = op->getParentOp(); parent && parent != func;
       parent = parent->getParentOp()) {
    if (!isa<affine::AffineForOp, affine::AffineIfOp>(parent))
      continue;
    if (!first)
      os << ", ";
    first = false;
    os << parent->getName().getStringRef();
  }
  os << "])";
  return os.str();
}

static std::string buildEffectiveDomainText(Operation *op, func::FuncOp func,
                                            GuardKind guardKind) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << buildDomainText(op, func);
  os << "; guard=" << stringifyGuardKind(guardKind);
  return os.str();
}

static std::string buildScheduleText(Operation *op, func::FuncOp func,
                                     AccessId accessId) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "lexical-access-" << accessId
     << "(enclosing-affine-for-depth="
     << countEnclosingAffineFors(op, func) << ")";
  return os.str();
}

static MemRefId getOrCreateMemRefId(PolyhedralScop &scop, Value memref) {
  for (auto pair : llvm::enumerate(scop.memrefs)) {
    if (pair.value() == memref)
      return pair.index();
  }
  scop.memrefs.push_back(memref);
  return scop.memrefs.size() - 1;
}

static void addAccessCentricStmt(PolyhedralScop &scop, Operation *op,
                                 Value memref, AccessKind accessKind,
                                 AffineMap accessMap) {
  AccessId accessId = scop.accesses.size();
  StmtId stmtId = scop.statements.size();
  GuardKind guardKind = hasEnclosingAffineIf(op, scop.func)
                            ? GuardKind::AffineIf
                            : GuardKind::None;

  PolyhedralStmt stmt;
  stmt.stmtId = stmtId;
  stmt.name = ("S" + std::to_string(stmtId) + "_access" +
               std::to_string(accessId));
  stmt.anchor = op;
  stmt.kind = StmtKind::AccessCentric;
  stmt.accessIds.push_back(accessId);
  stmt.domainText = buildDomainText(op, scop.func);
  stmt.scheduleText = buildScheduleText(op, scop.func, accessId);
  scop.statements.push_back(std::move(stmt));

  PolyhedralAccess access;
  access.accessId = accessId;
  access.stmtId = stmtId;
  access.memrefId = getOrCreateMemRefId(scop, memref);
  access.op = op;
  access.memref = memref;
  access.kind = accessKind;
  access.guardKind = guardKind;
  access.affineMapText = printAffineMap(accessMap);
  access.domainText = scop.statements.back().domainText;
  access.effectiveDomainText =
      buildEffectiveDomainText(op, scop.func, guardKind);
  access.islRelationText = "TODO: isl relation conversion";
  scop.accesses.push_back(std::move(access));
}

} // namespace

PolyhedralScop PolyhedralScopBuilder::build(func::FuncOp func,
                                            llvm::StringRef stageName) {
  PolyhedralScop scop;
  scop.func = func;
  scop.functionName = func.getSymName().str();
  scop.stageName = stageName.str();

  func.walk([&](affine::AffineForOp) { ++scop.affineForCount; });
  func.walk([&](affine::AffineLoadOp loadOp) {
    ++scop.affineLoadCount;
    addAccessCentricStmt(scop, loadOp.getOperation(), loadOp.getMemRef(),
                         AccessKind::Read, loadOp.getAffineMap());
  });
  func.walk([&](affine::AffineStoreOp storeOp) {
    ++scop.affineStoreCount;
    addAccessCentricStmt(scop, storeOp.getOperation(), storeOp.getMemRef(),
                         AccessKind::MustWrite, storeOp.getAffineMap());
  });

  return scop;
}
