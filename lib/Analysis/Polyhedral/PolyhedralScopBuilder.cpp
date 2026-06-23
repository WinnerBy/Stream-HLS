#include "streamhls/Analysis/Polyhedral/PolyhedralScopBuilder.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccessFootprint.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralGuardDomain.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralFlowWawDiagnostics.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIslEvidence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAnalysisUtils.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralHlsPrep.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralPartition.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScheduleTree.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralSliceUtils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/map.h"
#endif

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

static std::string printLocation(Operation *op) {
  if (!op)
    return "<unknown>";
  std::string text;
  llvm::raw_string_ostream os(text);
  op->getLoc().print(os);
  return os.str();
}

static std::string unavailableText() { return "<unavailable>"; }

static std::string memrefTupleName(MemRefId memrefId) {
  return "M" + std::to_string(memrefId);
}

static std::string stmtTupleName(StmtId stmtId) {
  return "S" + std::to_string(stmtId);
}

static bool isConvertedIsl(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static std::string extractUnavailableReason(llvm::StringRef text) {
  if (!text.starts_with("<unavailable: "))
    return "isl conversion failed";
  size_t end = text.find('>');
  if (end == llvm::StringRef::npos)
    return text.str();
  return text.slice(14, end - 14).str();
}

static void incrementHistogram(
    llvm::SmallVectorImpl<std::pair<std::string, unsigned>> &histogram,
    llvm::StringRef reason) {
  for (auto &entry : histogram) {
    if (entry.first == reason) {
      ++entry.second;
      return;
    }
  }
  histogram.emplace_back(reason.str(), 1);
}

struct BuilderContext {
  func::FuncOp func;
  PolyhedralScop scop;
  PolyhedralBuildOptions options;
  DenseMap<Operation *, unsigned> originalOpIndex;
  DenseMap<unsigned, SmallVector<unsigned, 4>> instancesByOriginalOpId;
  DenseSet<Operation *> storesWithWriteRootedStmt;
  unsigned lexicalOrder = 0;

  MemRefId getOrCreateMemRefId(Value memref) {
    for (auto pair : llvm::enumerate(scop.memrefs)) {
      if (pair.value() == memref)
        return pair.index();
    }
    scop.memrefs.push_back(memref);
    return scop.memrefs.size() - 1;
  }

  unsigned registerOriginalOp(Operation *op, AccessKind kind, AffineMap map) {
    auto it = originalOpIndex.find(op);
    if (it != originalOpIndex.end())
      return it->second;

    unsigned originalOpId = scop.originalAccesses.size();
    originalOpIndex[op] = originalOpId;

    PolyhedralOriginalAccess original;
    original.originalOpId = originalOpId;
    original.op = op;
    original.kind = kind;
    original.opName = op->getName().getStringRef().str();
    original.locText = printLocation(op);
    original.affineMapText = printAffineMap(map);

    if (auto loadOp = dyn_cast<affine::AffineLoadOp>(op)) {
      original.memref = loadOp.getMemRef();
    } else if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
      original.memref = storeOp.getMemRef();
    }
    original.memrefId = getOrCreateMemRefId(original.memref);
    scop.originalAccesses.push_back(original);
    return originalOpId;
  }

  bool opHasAnyInstance(Operation *op) const {
    auto it = originalOpIndex.find(op);
    if (it == originalOpIndex.end())
      return false;
    auto instIt = instancesByOriginalOpId.find(it->second);
    return instIt != instancesByOriginalOpId.end() && !instIt->second.empty();
  }

  unsigned makeAccessInstance(Operation *op, AccessKind kind, AffineMap map,
                              StmtId stmtId) {
    unsigned originalOpId = registerOriginalOp(op, kind, map);

    unsigned firstInstanceId = 0;
    bool hasPriorInstance = false;
    if (auto it = instancesByOriginalOpId.find(originalOpId);
        it != instancesByOriginalOpId.end() && !it->second.empty()) {
      hasPriorInstance = true;
      firstInstanceId = it->second.front();
    }

    PolyhedralAccess instance;
    instance.accessInstanceId = scop.accessInstances.size();
    instance.originalOpId = originalOpId;
    instance.stmtId = stmtId;
    instance.op = op;
    instance.kind = kind;
    instance.guardKind = detectGuardKind(op, func);
    instance.affineMapText = printAffineMap(map);

    if (auto loadOp = dyn_cast<affine::AffineLoadOp>(op)) {
      instance.memref = loadOp.getMemRef();
    } else if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
      instance.memref = storeOp.getMemRef();
    }
    instance.memrefId = getOrCreateMemRefId(instance.memref);
    instance.accessTupleName = memrefTupleName(instance.memrefId);

    if (auto domain = buildDomainTextForOp(op))
      instance.domainText = *domain;
    else
      instance.domainText = unavailableText();

    instance.effectiveDomainText =
        buildEffectiveDomainText(instance.domainText, instance.guardKind);

    if (auto relation = buildRelationTextForAccess(op))
      instance.relationText = *relation;
    else
      instance.relationText = unavailableText();

    if (hasPriorInstance) {
      instance.isClonedInstance = true;
      instance.clonedFromAccessInstanceId = firstInstanceId;
    }

    scop.accessInstances.push_back(std::move(instance));
    instancesByOriginalOpId[originalOpId].push_back(instance.accessInstanceId);
    return instance.accessInstanceId;
  }

  void attachInstanceToStmt(unsigned accessInstanceId, PolyhedralStmt &stmt) {
    scop.accessInstances[accessInstanceId].stmtId = stmt.stmtId;
    stmt.accessInstanceIds.push_back(accessInstanceId);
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
    if (anchor) {
      collectEnclosingLoopBand(anchor, func, stmt.loopBand);
      populateScheduleSite(stmt, func);
    }
    return stmt;
  }

  void populateIslForInstance(unsigned accessInstanceId,
                              llvm::StringRef stmtTuple) {
    PolyhedralAccess &instance = scop.accessInstances[accessInstanceId];
    auto relation = buildRelationForAccess(instance.op);
    if (!relation) {
      instance.islRelationText =
          unavailableIslText("relation extraction failed");
      finalizeGuardToDomainForAccess(instance, nullptr, false,
                                       "relation extraction failed");
      return;
    }

    std::string unsupportedReason;
    if (instance.guardKind == GuardKind::AffineIf &&
        relation->getNumLocalVars() > 0) {
      unsupportedReason =
          "affine.if guard contains symbols/local dims not supported";
    }

    auto islMap = convertRelationToIslMap(*relation, stmtTuple,
                                          instance.accessTupleName, scop.islCtxOwner,
                                          unsupportedReason);
    instance.symbolNames = islMap.symbolNames;
    if (!islMap.parsed) {
      instance.islRelationText = islMap.text;
      if (!islMap.parseError.empty())
        instance.islRelationText += " (" + islMap.parseError + ")";
      finalizeGuardToDomainForAccess(
          instance, &*relation, false,
          unsupportedReason.empty() ? extractUnavailableReason(islMap.text)
                                    : unsupportedReason);
      return;
    }

    unsigned memrefRank = 0;
    if (instance.memref)
      memrefRank = cast<MemRefType>(instance.memref.getType()).getRank();
    if (memrefRank > 0 && !validateAccessRelationIslMap(islMap.text, memrefRank)) {
      instance.islRelationText = unavailableIslText(
          "ISL map output rank mismatch vs memref rank");
      finalizeGuardToDomainForAccess(instance, &*relation, false,
                                       "ISL map output rank mismatch");
      return;
    }

    instance.islRelationText = islMap.text;
    if (isl_map *liveMap =
            isl_map_read_from_str(scop.islCtxOwner.get(), islMap.text.c_str()))
      instance.islRelationMap = OwnedIslMap(liveMap);
    finalizeGuardToDomainForAccess(instance, &*relation, true, "");
  }

  void populateIslForStatement(PolyhedralStmt &stmt) {
    auto domain = buildDomainConstraintsForOp(
        stmt.rootOp ? stmt.rootOp : stmt.anchor);
    if (domain) {
      auto islDomain =
          convertConstraintsToIslSet(*domain, stmt.domainTupleName, scop.islCtxOwner);
      stmt.islDomainText = islDomain.text;
      for (const std::string &symbol : islDomain.symbolNames) {
        if (!llvm::is_contained(scop.scopSymbolNames, symbol))
          scop.scopSymbolNames.push_back(symbol);
      }
      if (!islDomain.parsed && !islDomain.parseError.empty())
        stmt.islDomainText += " (" + islDomain.parseError + ")";
    } else {
      stmt.islDomainText = unavailableIslText("domain extraction failed");
    }

    auto dimNames = buildScheduleDimNames(stmt.loopBand);
    auto islSchedule = buildScheduleIslMap(stmt.domainTupleName, dimNames,
                                           stmt.lexicalOrder, scop.islCtxOwner);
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
    for (AccessId instanceId : stmt.accessInstanceIds)
      populateIslForInstance(instanceId, stmt.domainTupleName);

    scop.statements.push_back(std::move(stmt));
  }

  void collectSameBlockPrecedingLoads(affine::AffineStoreOp storeOp,
                                      PolyhedralStmt &stmt) {
    Operation *store = storeOp.getOperation();
    Block *block = store->getBlock();
    for (Operation &op : block->getOperations()) {
      if (&op == store)
        break;
      if (auto loadOp = dyn_cast<affine::AffineLoadOp>(&op)) {
        unsigned loadInstanceId = makeAccessInstance(
            &op, AccessKind::Read, loadOp.getAffineMap(), stmt.stmtId);
        attachInstanceToStmt(loadInstanceId, stmt);
      }
    }
  }

  void buildWriteRootedStatements() {
    func.walk([&](affine::AffineStoreOp storeOp) {
      Operation *store = storeOp.getOperation();
      if (storesWithWriteRootedStmt.contains(store))
        return;

      Block *block = store->getBlock();
      auto stmt = beginStatement(StatementKind::WriteRooted, store, store,
                                 block);

      unsigned storeInstanceId = makeAccessInstance(
          store, AccessKind::MustWrite, storeOp.getAffineMap(), stmt.stmtId);
      attachInstanceToStmt(storeInstanceId, stmt);
      storesWithWriteRootedStmt.insert(store);

      BackwardSliceResult slice = collectConservativeBackwardSlice(storeOp);
      if (slice.success) {
        stmt.internalOps = std::move(slice.internalOps);
        for (Operation *loadOp : slice.loadOps) {
          auto affineLoad = cast<affine::AffineLoadOp>(loadOp);
          unsigned loadInstanceId = makeAccessInstance(
              loadOp, AccessKind::Read, affineLoad.getAffineMap(), stmt.stmtId);
          attachInstanceToStmt(loadInstanceId, stmt);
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
        if (opHasAnyInstance(&op))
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
          unsigned instanceId = makeAccessInstance(
              op, AccessKind::Read, loadOp.getAffineMap(), stmt.stmtId);
          attachInstanceToStmt(instanceId, stmt);
        } else if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
          unsigned instanceId = makeAccessInstance(
              op, AccessKind::MustWrite, storeOp.getAffineMap(), stmt.stmtId);
          attachInstanceToStmt(instanceId, stmt);
          if (!stmt.rootOp)
            stmt.rootOp = op;
        }
      }

      finalizeStatement(stmt);
    }
  }

  void buildAccessCentricFallback() {
    auto handleAccess = [&](Operation *op, AccessKind kind, AffineMap map) {
      if (opHasAnyInstance(op))
        return;
      auto stmt =
          beginStatement(StatementKind::AccessCentric, op, op, op->getBlock());
      unsigned instanceId = makeAccessInstance(op, kind, map, stmt.stmtId);
      attachInstanceToStmt(instanceId, stmt);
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

  void finalizeSharedLoadDiagnostics() {
    for (const auto &entry : instancesByOriginalOpId) {
      unsigned originalOpId = entry.first;
      const SmallVector<unsigned, 4> &instanceIds = entry.second;
      if (instanceIds.size() <= 1)
        continue;
      if (originalOpId >= scop.originalAccesses.size())
        continue;
      if (scop.originalAccesses[originalOpId].kind != AccessKind::Read)
        continue;

      std::string diag =
          llvm::formatv("shared-load: originalOp O{0} has read instances",
                        originalOpId)
              .str();
      for (unsigned instanceId : instanceIds) {
        const PolyhedralAccess &instance = scop.accessInstances[instanceId];
        diag += llvm::formatv(" A{0}(S{1})", instanceId, instance.stmtId).str();
      }
      scop.sharedLoadDiagnostics.push_back(std::move(diag));
    }
  }

  void computeCoverageReport() {
    PolyhedralCoverage &cov = scop.coverage;
    cov.stmtCount = scop.statements.size();
    cov.originalAccessCount = scop.originalAccesses.size();
    cov.accessInstanceCount = scop.accessInstances.size();

    for (const PolyhedralAccess &instance : scop.accessInstances) {
      if (instance.kind == AccessKind::Read)
        ++cov.readInstanceCount;
      else if (instance.kind == AccessKind::MustWrite)
        ++cov.writeInstanceCount;

      if (instance.guardKind == GuardKind::AffineIf)
        ++cov.guardedInstanceCount;
      if (!instance.symbolNames.empty())
        ++cov.symbolicInstanceCount;
      if (instance.isClonedInstance)
        ++cov.clonedInstanceCount;

      bool converted = isConvertedIsl(instance.islRelationText);
      if (instance.kind == AccessKind::Read) {
        if (converted)
          ++cov.convertedReadInstances;
      } else if (instance.kind == AccessKind::MustWrite) {
        if (converted)
          ++cov.convertedWriteInstances;
      }

      if (!converted) {
        ++cov.skippedInstances;
        std::string reason = extractUnavailableReason(instance.islRelationText);
        if (llvm::StringRef(reason).contains("local/floordiv"))
          ++cov.localUnsupportedCount;
        incrementHistogram(cov.unsupportedReasonHistogram, reason);
      }
    }

    for (const auto &entry : instancesByOriginalOpId) {
      if (entry.second.size() <= 1)
        continue;
      if (entry.first >= scop.originalAccesses.size())
        continue;
      if (scop.originalAccesses[entry.first].kind == AccessKind::Read)
        ++cov.sharedOriginalAccessCount;
    }
  }

  void mergeUnionStats(const UnionBuildResult &build) {
    scop.islUnionSkipped += build.skipped;
    for (const std::string &reason : build.skippedReasons)
      scop.islUnionSkippedReasons.push_back(reason);
  }

  void buildUnionMaps() {
    std::string domainUnion;
    SmallVector<std::string, 8> islDomains;
    SmallVector<std::string, 8> readMaps;
    SmallVector<std::string, 8> writeMaps;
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
      if (isConvertedIsl(stmt.islDomainText))
        islDomains.push_back(stmt.islDomainText);
      if (isConvertedIsl(stmt.islScheduleText))
        islScheduleMaps.push_back(stmt.islScheduleText);
      appendText(scop.scheduleUnionMapText, stmt.islScheduleText);

      for (AccessId instanceId : stmt.accessInstanceIds) {
        const PolyhedralAccess &instance = scop.accessInstances[instanceId];
        if (!isConvertedIsl(instance.islRelationText))
          continue;
        if (instance.kind == AccessKind::Read) {
          readMaps.push_back(instance.relationText);
          islReadMaps.push_back(instance.islRelationText);
        } else if (instance.kind == AccessKind::MustWrite) {
          writeMaps.push_back(instance.relationText);
          islWriteMaps.push_back(instance.islRelationText);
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

    auto islDomainUnion = unionIslSets(islDomains, scop.islCtxOwner);
    scop.islUnionDomainText = islDomainUnion.result.text;
    scop.islUnionDomainEntries = islDomainUnion.entries;
    mergeUnionStats(islDomainUnion);

    auto islReadUnion = unionIslMaps(islReadMaps, scop.islCtxOwner);
    scop.islReadUnionMapText = islReadUnion.result.text;
    scop.islReadUnionMap = std::move(islReadUnion.liveUnionMap);
    scop.islUnionReadEntries = islReadUnion.entries;
    mergeUnionStats(islReadUnion);

    auto islWriteUnion = unionIslMaps(islWriteMaps, scop.islCtxOwner);
    scop.islWriteUnionMapText = islWriteUnion.result.text;
    scop.islWriteUnionMap = std::move(islWriteUnion.liveUnionMap);
    scop.islUnionWriteEntries = islWriteUnion.entries;
    mergeUnionStats(islWriteUnion);

    auto islScheduleUnion = unionIslMaps(islScheduleMaps, scop.islCtxOwner);
    scop.islScheduleUnionMapText = islScheduleUnion.result.text;
    scop.islUnionScheduleEntries = islScheduleUnion.entries;
    mergeUnionStats(islScheduleUnion);

    buildOriginalIslSchedule(scop, scop.islCtxOwner);

    if (options.computeFlowSmoke) {
      scop.dependenceFacts.clear();
      scop.dependences =
          computeDependenceDiagnostics(scop, scop.islCtxOwner, &scop.dependenceFacts);
      scop.flowSmokeStatus = scop.dependences.raw.status;
    }
  }
};

} // namespace

PolyhedralScop PolyhedralScopBuilder::build(func::FuncOp func,
                                            llvm::StringRef stageName) {
  PolyhedralBuildOptions options;
  options.stageName = stageName.str();
  return build(func, options);
}

PolyhedralScop PolyhedralScopBuilder::build(func::FuncOp func,
                                            const PolyhedralBuildOptions &options) {
  BuilderContext ctx;
  ctx.func = func;
  ctx.options = options;
  ctx.scop.func = func;
  ctx.scop.functionName = func.getSymName().str();
  ctx.scop.stageName = options.stageName;
  ctx.scop.sourceKind = options.sourceKind;
  ctx.scop.prepPipeline = options.prepPipeline;
  ctx.scop.prepPassCount = options.prepPassCount;
  ctx.scop.validationMode = options.validationMode;
  ctx.scop.groupingMode = "write-rooted-with-fallback";

  func.walk([&](affine::AffineForOp) { ++ctx.scop.affineForCount; });
  func.walk([&](affine::AffineLoadOp) { ++ctx.scop.affineLoadCount; });
  func.walk([&](affine::AffineStoreOp) { ++ctx.scop.affineStoreCount; });

  ctx.buildWriteRootedStatements();
  ctx.buildAffineBlockStatements();
  ctx.buildAccessCentricFallback();
  ctx.finalizeSharedLoadDiagnostics();
  ctx.computeCoverageReport();
  updateScopGuardToDomainSummary(ctx.scop);
  ctx.buildUnionMaps();
  if (options.computeFlowSmoke || options.dumpDataflowGraph ||
      options.dumpPartitionOpportunities || options.dumpHlsPrepPlan) {
    buildAccessFootprints(ctx.scop, ctx.scop.islCtxOwner);
    buildFootprintOverlaps(ctx.scop);
    computeFootprintDiagnostics(ctx.scop);
  }
  if (options.computeFlowSmoke)
    buildScheduleFilteredWawDiagnostics(ctx.scop, ctx.scop.islCtxOwner,
                                        &ctx.scop.dependenceFacts);
  if (options.computeFlowSmoke)
    buildFlowWawDiagnostics(ctx.scop, options, ctx.scop, ctx.scop.islCtxOwner);
  if (options.dumpDataflowGraph || options.dumpPartitionOpportunities ||
      options.dumpHlsPrepPlan) {
    ctx.scop.dataflowGraph = buildPolyhedralDataflowGraph(ctx.scop);
    ctx.scop.reductions =
        detectPolyhedralReductions(ctx.scop, ctx.scop.dataflowGraph);
    applyReductionDiagnostics(ctx.scop, ctx.scop.dataflowGraph);
    ctx.scop.arrayBankingDiagnostics = detectArrayBankingDiagnostics(
        ctx.scop, ctx.scop.dataflowGraph);
    ctx.scop.arrayBankingSummary =
        summarizeArrayBankingDiagnostics(ctx.scop.arrayBankingDiagnostics);
    applyArrayBankingFeatures(ctx.scop.dataflowGraph.features,
                              ctx.scop.arrayBankingSummary);
  }
  if (options.dumpPartitionOpportunities || options.dumpHlsPrepPlan) {
    ctx.scop.partitionOpportunities = detectPolyhedralPartitionOpportunities(
        ctx.scop, ctx.scop.dataflowGraph);
    ctx.scop.dseFeatures = computePolyhedralDseFeatures(
        ctx.scop, ctx.scop.partitionOpportunities);
    applyArrayBankingDseFeatures(ctx.scop.dseFeatures,
                                 ctx.scop.arrayBankingSummary);
  }
  if (options.dumpHlsPrepPlan)
    ctx.scop.hlsPrepPlan = buildPolyhedralHlsPrepPlan(ctx.scop);

  if (options.computeFlowSmoke || options.dumpDataflowGraph)
    finalizeIslEvidenceSummary(ctx.scop);

  if (options.computeFlowSmoke || options.dumpDataflowGraph)
    finalizePolyhedralEvidenceCore(ctx.scop);

  return std::move(ctx.scop);
}
