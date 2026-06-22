#include "streamhls/Analysis/Polyhedral/PolyhedralScopBuilder.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAnalysisUtils.h"

#include "llvm/ADT/DenseSet.h"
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

static std::string unavailableText() { return "<unavailable>"; }

struct BuilderContext {
  func::FuncOp func;
  PolyhedralScop scop;
  DenseSet<Operation *> assignedAccessOps;
  unsigned lexicalOrder = 0;

  MemRefId getOrCreateMemRefId(Value memref) {
    for (auto pair : llvm::enumerate(scop.memrefs)) {
      if (pair.value() == memref)
        return pair.index();
    }
    scop.memrefs.push_back(memref);
    return scop.memrefs.size() - 1;
  }

  unsigned makeAccess(Operation *op, AccessKind kind, AffineMap map) {
    PolyhedralAccess access;
    access.accessId = scop.accesses.size();
    access.op = op;
    access.kind = kind;
    access.guardKind = detectGuardKind(op, func);
    access.affineMapText = printAffineMap(map);

    if (auto loadOp = dyn_cast<affine::AffineLoadOp>(op)) {
      access.memref = loadOp.getMemRef();
    } else if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
      access.memref = storeOp.getMemRef();
    }
    access.memrefId = getOrCreateMemRefId(access.memref);

    if (auto domain = buildDomainTextForOp(op))
      access.domainText = *domain;
    else
      access.domainText = unavailableText();

    access.effectiveDomainText =
        buildEffectiveDomainText(access.domainText, access.guardKind);

    if (auto relation = buildRelationTextForAccess(op))
      access.relationText = *relation;
    else
      access.relationText = unavailableText();

    if (auto islRelation = tryConvertRelationToIsl(access.relationText))
      access.islRelationText = *islRelation;
    else
      access.islRelationText = unavailableText();

    scop.accesses.push_back(access);
    assignedAccessOps.insert(op);
    return access.accessId;
  }

  void attachAccessToStmt(unsigned accessId, PolyhedralStmt &stmt) {
    scop.accesses[accessId].stmtId = stmt.stmtId;
    stmt.accessIds.push_back(accessId);
  }

  PolyhedralStmt beginStatement(StatementKind kind, Operation *anchor,
                                Operation *rootOp, Block *block) {
    PolyhedralStmt stmt;
    stmt.stmtId = scop.statements.size();
    stmt.kind = kind;
    stmt.anchor = anchor;
    stmt.rootOp = rootOp;
    stmt.block = block;
    stmt.lexicalOrder = lexicalOrder++;
    if (anchor)
      collectEnclosingLoopBand(anchor, func, stmt.loopBand);
    return stmt;
  }

  void finalizeStatement(PolyhedralStmt &stmt) {
    Operation *domainOp = stmt.rootOp ? stmt.rootOp : stmt.anchor;
    if (domainOp) {
      if (auto domain = buildDomainTextForOp(domainOp))
        stmt.domainText = *domain;
      else
        stmt.domainText = unavailableText();
    } else {
      stmt.domainText = unavailableText();
    }
    stmt.scheduleText = buildScheduleText(stmt.loopBand, stmt.lexicalOrder);

    switch (stmt.kind) {
    case StatementKind::WriteRooted:
      stmt.name = "S" + std::to_string(stmt.stmtId) + "_write";
      ++scop.writeRootedStmtCount;
      break;
    case StatementKind::AffineBlock:
      stmt.name = "S" + std::to_string(stmt.stmtId) + "_block";
      ++scop.affineBlockStmtCount;
      break;
    case StatementKind::AccessCentric:
      stmt.name = "S" + std::to_string(stmt.stmtId) + "_access";
      ++scop.accessCentricStmtCount;
      break;
    default:
      stmt.name = "S" + std::to_string(stmt.stmtId);
      break;
    }

    scop.statements.push_back(std::move(stmt));
  }

  void buildWriteRootedStatements() {
    func.walk([&](affine::AffineStoreOp storeOp) {
      Operation *store = storeOp.getOperation();
      if (assignedAccessOps.contains(store))
        return;

      Block *block = store->getBlock();
      auto stmt = beginStatement(StatementKind::WriteRooted, store, store,
                                 block);

      unsigned storeAccessId =
          makeAccess(store, AccessKind::MustWrite, storeOp.getAffineMap());
      attachAccessToStmt(storeAccessId, stmt);

      for (Operation &op : block->getOperations()) {
        if (&op == store)
          break;
        if (assignedAccessOps.contains(&op))
          continue;
        if (auto loadOp = dyn_cast<affine::AffineLoadOp>(&op)) {
          unsigned loadAccessId = makeAccess(&op, AccessKind::Read,
                                             loadOp.getAffineMap());
          attachAccessToStmt(loadAccessId, stmt);
        }
      }

      finalizeStatement(stmt);
    });
  }

  void buildAffineBlockStatements() {
    for (Block &block : func.getBody().getBlocks()) {
      SmallVector<Operation *, 8> pendingOps;
      for (Operation &op : block) {
        if (assignedAccessOps.contains(&op))
          continue;
        if (isa<affine::AffineLoadOp, affine::AffineStoreOp>(&op))
          pendingOps.push_back(&op);
      }
      if (pendingOps.empty())
        continue;

      auto stmt = beginStatement(StatementKind::AffineBlock, pendingOps.front(),
                                 /*rootOp=*/nullptr, &block);

      for (Operation *op : pendingOps) {
        if (auto loadOp = dyn_cast<affine::AffineLoadOp>(op)) {
          unsigned accessId =
              makeAccess(op, AccessKind::Read, loadOp.getAffineMap());
          attachAccessToStmt(accessId, stmt);
        } else if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
          unsigned accessId = makeAccess(op, AccessKind::MustWrite,
                                        storeOp.getAffineMap());
          attachAccessToStmt(accessId, stmt);
          if (!stmt.rootOp)
            stmt.rootOp = op;
        }
      }

      finalizeStatement(stmt);
    }
  }

  void buildAccessCentricFallback() {
    auto handleAccess = [&](Operation *op, AccessKind kind, AffineMap map) {
      if (assignedAccessOps.contains(op))
        return;
      auto stmt =
          beginStatement(StatementKind::AccessCentric, op, op, op->getBlock());
      unsigned accessId = makeAccess(op, kind, map);
      attachAccessToStmt(accessId, stmt);
      finalizeStatement(stmt);
    };

    func.walk([&](affine::AffineLoadOp loadOp) {
      handleAccess(loadOp.getOperation(), AccessKind::Read,
                   loadOp.getAffineMap());
    });
    func.walk([&](affine::AffineStoreOp storeOp) {
      handleAccess(storeOp.getOperation(), AccessKind::MustWrite,
                   storeOp.getAffineMap());
    });
  }
};

} // namespace

PolyhedralScop PolyhedralScopBuilder::build(func::FuncOp func,
                                            llvm::StringRef stageName) {
  BuilderContext ctx;
  ctx.func = func;
  ctx.scop.func = func;
  ctx.scop.functionName = func.getSymName().str();
  ctx.scop.stageName = stageName.str();
  ctx.scop.groupingMode = "write-rooted-with-fallback";

  func.walk([&](affine::AffineForOp) { ++ctx.scop.affineForCount; });
  func.walk([&](affine::AffineLoadOp) { ++ctx.scop.affineLoadCount; });
  func.walk([&](affine::AffineStoreOp) { ++ctx.scop.affineStoreCount; });

  ctx.buildWriteRootedStatements();
  ctx.buildAffineBlockStatements();
  ctx.buildAccessCentricFallback();

  return std::move(ctx.scop);
}
