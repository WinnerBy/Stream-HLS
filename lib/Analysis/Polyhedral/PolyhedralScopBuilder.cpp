#include "streamhls/Analysis/Polyhedral/PolyhedralScopBuilder.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAnalysisUtils.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralSliceUtils.h"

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

static std::string memrefTupleName(MemRefId memrefId) {
  return "M" + std::to_string(memrefId);
}

static std::string stmtTupleName(StmtId stmtId) {
  return "S" + std::to_string(stmtId);
}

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

  unsigned makeAccess(Operation *op, AccessKind kind, AffineMap map,
                      StmtId stmtIdForTuple) {
    PolyhedralAccess access;
    access.accessId = scop.accesses.size();
    access.stmtId = stmtIdForTuple;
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
    access.accessTupleName = memrefTupleName(access.memrefId);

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
    stmt.domainTupleName = stmtTupleName(stmt.stmtId);
    stmt.kind = kind;
    stmt.anchor = anchor;
    stmt.rootOp = rootOp;
    stmt.block = block;
    stmt.lexicalOrder = lexicalOrder++;
    if (anchor)
      collectEnclosingLoopBand(anchor, func, stmt.loopBand);
    return stmt;
  }

  void populateIslForAccess(unsigned accessId, llvm::StringRef stmtTupleName) {
    PolyhedralAccess &access = scop.accesses[accessId];
    if (access.guardKind == GuardKind::AffineIf) {
      access.islRelationText =
          unavailableIslText("guarded access ISL conversion pending");
      return;
    }
    auto relation = buildRelationForAccess(access.op);
    if (!relation) {
      access.islRelationText = unavailableIslText("relation extraction failed");
      return;
    }
    auto islMap = convertRelationToIslMap(*relation, stmtTupleName,
                                          access.accessTupleName);
    access.islRelationText = islMap.text;
    if (!islMap.parsed && !islMap.parseError.empty())
      access.islRelationText += " (" + islMap.parseError + ")";
  }

  void populateIslForStatement(PolyhedralStmt &stmt) {
    auto domain = buildDomainConstraintsForOp(
        stmt.rootOp ? stmt.rootOp : stmt.anchor);
    if (domain) {
      auto islDomain =
          convertConstraintsToIslSet(*domain, stmt.domainTupleName);
      stmt.islDomainText = islDomain.text;
      if (!islDomain.parsed && !islDomain.parseError.empty())
        stmt.islDomainText += " (" + islDomain.parseError + ")";
    } else {
      stmt.islDomainText = unavailableIslText("domain extraction failed");
    }

    auto dimNames = buildScheduleDimNames(stmt.loopBand);
    auto islSchedule =
        buildScheduleIslMap(stmt.domainTupleName, dimNames, stmt.lexicalOrder);
    stmt.islScheduleText = islSchedule.text;
#if STREAMHLS_ENABLE_POLYHEDRAL
    if (!islSchedule.parsed)
      stmt.islScheduleText =
          unavailableIslText(islSchedule.parseError.empty()
                                   ? "schedule parse failed"
                                   : islSchedule.parseError);
#endif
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
      stmt.name = stmt.domainTupleName + "_write";
      ++scop.writeRootedStmtCount;
      break;
    case StatementKind::AffineBlock:
      stmt.name = stmt.domainTupleName + "_block";
      ++scop.affineBlockStmtCount;
      break;
    case StatementKind::AccessCentric:
      stmt.name = stmt.domainTupleName + "_access";
      ++scop.accessCentricStmtCount;
      break;
    default:
      stmt.name = stmt.domainTupleName;
      break;
    }

    populateIslForStatement(stmt);
    for (AccessId accessId : stmt.accessIds)
      populateIslForAccess(accessId, stmt.domainTupleName);

    scop.statements.push_back(std::move(stmt));
  }

  void collectSameBlockPrecedingLoads(affine::AffineStoreOp storeOp,
                                      PolyhedralStmt &stmt) {
    Operation *store = storeOp.getOperation();
    Block *block = store->getBlock();
    for (Operation &op : block->getOperations()) {
      if (&op == store)
        break;
      if (assignedAccessOps.contains(&op))
        continue;
      if (auto loadOp = dyn_cast<affine::AffineLoadOp>(&op)) {
        unsigned loadAccessId = makeAccess(&op, AccessKind::Read,
                                           loadOp.getAffineMap(), stmt.stmtId);
        attachAccessToStmt(loadAccessId, stmt);
      }
    }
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
          makeAccess(store, AccessKind::MustWrite, storeOp.getAffineMap(),
                     stmt.stmtId);
      attachAccessToStmt(storeAccessId, stmt);

      BackwardSliceResult slice = collectConservativeBackwardSlice(storeOp);
      if (slice.success) {
        stmt.internalOps = std::move(slice.internalOps);
        for (Operation *loadOp : slice.loadOps) {
          if (assignedAccessOps.contains(loadOp))
            continue; // shared-load: first owner wins
          auto affineLoad = cast<affine::AffineLoadOp>(loadOp);
          unsigned loadAccessId =
              makeAccess(loadOp, AccessKind::Read, affineLoad.getAffineMap(),
                         stmt.stmtId);
          attachAccessToStmt(loadAccessId, stmt);
        }
      } else {
        collectSameBlockPrecedingLoads(storeOp, stmt);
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
              makeAccess(op, AccessKind::Read, loadOp.getAffineMap(), stmt.stmtId);
          attachAccessToStmt(accessId, stmt);
        } else if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
          unsigned accessId = makeAccess(op, AccessKind::MustWrite,
                                        storeOp.getAffineMap(), stmt.stmtId);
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
      unsigned accessId = makeAccess(op, kind, map, stmt.stmtId);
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

  void buildUnionMaps() {
    std::string domainUnion;
    SmallVector<std::string, 8> islDomains;
    SmallVector<std::string, 8> readMaps;
    SmallVector<std::string, 8> writeMaps;
    SmallVector<std::string, 8> scheduleMaps;
    SmallVector<std::string, 8> islReadMaps;
    SmallVector<std::string, 8> islWriteMaps;
    SmallVector<std::string, 8> islScheduleMaps;

    auto appendText = [](std::string &dst, llvm::StringRef piece) {
      if (piece.empty() || piece.starts_with("<unavailable"))
        return;
      if (!dst.empty())
        dst += "; ";
      dst += piece.str();
    };

    for (const PolyhedralStmt &stmt : scop.statements) {
      appendText(domainUnion, stmt.domainText);
      if (!llvm::StringRef(stmt.islDomainText).starts_with("<unavailable"))
        islDomains.push_back(stmt.islDomainText);
      if (!llvm::StringRef(stmt.islScheduleText).starts_with("<unavailable"))
        islScheduleMaps.push_back(stmt.islScheduleText);
      appendText(scop.scheduleUnionMapText, stmt.islScheduleText);

      for (AccessId accessId : stmt.accessIds) {
        const PolyhedralAccess &access = scop.accesses[accessId];
        if (llvm::StringRef(access.islRelationText).starts_with("<unavailable"))
          continue;
        if (access.kind == AccessKind::Read) {
          readMaps.push_back(access.relationText);
          islReadMaps.push_back(access.islRelationText);
        } else if (access.kind == AccessKind::MustWrite) {
          writeMaps.push_back(access.relationText);
          islWriteMaps.push_back(access.islRelationText);
        }
      }
    }

    scop.unionDomainText = domainUnion.empty() ? unavailableText() : domainUnion;

    auto joinPresburgerMaps = [](const SmallVector<std::string, 8> &maps) {
      std::string joined;
      for (llvm::StringRef map : maps) {
        if (map.empty() || map.starts_with("<unavailable"))
          continue;
        if (!joined.empty())
          joined += "; ";
        joined += map.str();
      }
      return joined.empty() ? unavailableText() : joined;
    };

    scop.readUnionMapText = joinPresburgerMaps(readMaps);
    scop.writeUnionMapText = joinPresburgerMaps(writeMaps);
    if (scop.scheduleUnionMapText.empty())
      scop.scheduleUnionMapText = unavailableText();

    auto islDomainUnion = unionIslSets(islDomains);
    scop.islUnionDomainText = islDomainUnion.text;
    auto islReadUnion = unionIslMaps(islReadMaps);
    scop.islReadUnionMapText = islReadUnion.text;
    auto islWriteUnion = unionIslMaps(islWriteMaps);
    scop.islWriteUnionMapText = islWriteUnion.text;
    auto islScheduleUnion = unionIslMaps(islScheduleMaps);
    scop.islScheduleUnionMapText = islScheduleUnion.text;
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
  ctx.buildUnionMaps();

  return std::move(ctx.scop);
}
