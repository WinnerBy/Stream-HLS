#include "streamhls/Analysis/Polyhedral/PolyhedralDump.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

namespace {

static void printMemRef(Value memref, llvm::raw_ostream &os) {
  if (!memref) {
    os << "<null>";
    return;
  }
  memref.print(os);
}

static void printOp(Operation *op, llvm::raw_ostream &os) {
  if (!op) {
    os << "<null>";
    return;
  }
  os << op->getName().getStringRef();
}

static void printJsonString(llvm::StringRef value, llvm::raw_ostream &os) {
  os << "\"";
  for (char c : value) {
    if (c == '"' || c == '\\')
      os << '\\' << c;
    else if (c == '\n')
      os << "\\n";
    else
      os << c;
  }
  os << "\"";
}

static void printInternalOps(const PolyhedralStmt &stmt, llvm::raw_ostream &os) {
  os << stmt.internalOps.size();
  for (Operation *op : stmt.internalOps) {
    os << " ";
    printOp(op, os);
  }
}

static void printCoverageHuman(const PolyhedralCoverage &cov,
                               llvm::raw_ostream &os) {
  os << "  coverage:\n";
  os << "    stmt_count: " << cov.stmtCount << "\n";
  os << "    original_access_count: " << cov.originalAccessCount << "\n";
  os << "    access_instance_count: " << cov.accessInstanceCount << "\n";
  os << "    read_instance_count: " << cov.readInstanceCount << "\n";
  os << "    write_instance_count: " << cov.writeInstanceCount << "\n";
  os << "    converted_read_instances: " << cov.convertedReadInstances << "\n";
  os << "    converted_write_instances: " << cov.convertedWriteInstances << "\n";
  os << "    skipped_instances: " << cov.skippedInstances << "\n";
  os << "    guarded_instance_count: " << cov.guardedInstanceCount << "\n";
  os << "    symbolic_instance_count: " << cov.symbolicInstanceCount << "\n";
  os << "    local_unsupported_count: " << cov.localUnsupportedCount << "\n";
  os << "    shared_original_access_count: " << cov.sharedOriginalAccessCount
     << "\n";
  os << "    cloned_instance_count: " << cov.clonedInstanceCount << "\n";
  os << "    unsupported_reasons:";
  if (cov.unsupportedReasonHistogram.empty())
    os << " <none>";
  else {
    for (const auto &entry : cov.unsupportedReasonHistogram)
      os << " " << entry.first << ": " << entry.second;
  }
  os << "\n";
}

static void printCoverageJson(const PolyhedralCoverage &cov,
                              llvm::raw_ostream &os) {
  os << "  \"coverage\": {\n";
  os << "    \"stmt_count\": " << cov.stmtCount << ",\n";
  os << "    \"original_access_count\": " << cov.originalAccessCount << ",\n";
  os << "    \"access_instance_count\": " << cov.accessInstanceCount << ",\n";
  os << "    \"read_instance_count\": " << cov.readInstanceCount << ",\n";
  os << "    \"write_instance_count\": " << cov.writeInstanceCount << ",\n";
  os << "    \"converted_read_instances\": " << cov.convertedReadInstances
     << ",\n";
  os << "    \"converted_write_instances\": " << cov.convertedWriteInstances
     << ",\n";
  os << "    \"skipped_instances\": " << cov.skippedInstances << ",\n";
  os << "    \"guarded_instance_count\": " << cov.guardedInstanceCount
     << ",\n";
  os << "    \"symbolic_instance_count\": " << cov.symbolicInstanceCount
     << ",\n";
  os << "    \"local_unsupported_count\": " << cov.localUnsupportedCount
     << ",\n";
  os << "    \"shared_original_access_count\": "
     << cov.sharedOriginalAccessCount << ",\n";
  os << "    \"cloned_instance_count\": " << cov.clonedInstanceCount
     << ",\n    \"unsupported_reasons\": {";
  for (auto it = cov.unsupportedReasonHistogram.begin();
       it != cov.unsupportedReasonHistogram.end(); ++it) {
    if (it != cov.unsupportedReasonHistogram.begin())
      os << ", ";
    printJsonString(it->first, os);
    os << ": " << it->second;
  }
  os << "}\n  },\n";
}

static void printDependenceResultHuman(llvm::StringRef label,
                                       const PolyhedralDependenceResult &dep,
                                       llvm::raw_ostream &os) {
  os << "    " << label << ":\n";
  os << "      status: " << dep.status << "\n";
  os << "      completeness: "
     << stringifyDependenceCompleteness(dep.completeness) << "\n";
  os << "      relation: " << dep.relationText << "\n";
  os << "      warnings:";
  if (dep.warnings.empty())
    os << " <none>";
  else {
    for (const std::string &warning : dep.warnings)
      os << " " << warning;
  }
  os << "\n";
}

static void printDependencesHuman(const PolyhedralDependenceDiagnostics &deps,
                                  bool computeDeps, llvm::raw_ostream &os) {
  os << "  dependences:\n";
  os << "    enabled: " << (computeDeps ? "true" : "false") << "\n";
  if (!computeDeps)
    return;

  os << "    dependence_coverage:\n";
  os << "      completeness: "
     << stringifyDependenceCompleteness(deps.coverage.completeness) << "\n";
  os << "      reason: " << deps.coverage.reason << "\n";
  os << "      read_instances: " << deps.coverage.readInstances << "\n";
  os << "      converted_read_instances: "
     << deps.coverage.convertedReadInstances << "\n";
  os << "      write_instances: " << deps.coverage.writeInstances << "\n";
  os << "      converted_write_instances: "
     << deps.coverage.convertedWriteInstances << "\n";
  os << "      skipped_instances: " << deps.coverage.skippedInstances << "\n";
  os << "      unsupported_reasons:";
  if (deps.coverage.unsupportedReasons.empty())
    os << " <none>";
  else {
    for (const auto &entry : deps.coverage.unsupportedReasons)
      os << " " << entry.first << ": " << entry.second;
  }
  os << "\n";

  printDependenceResultHuman("raw", deps.raw, os);
  printDependenceResultHuman("war", deps.war, os);
  printDependenceResultHuman("waw", deps.waw, os);
}

static void printDependenceResultJson(llvm::StringRef label,
                                      const PolyhedralDependenceResult &dep,
                                      llvm::raw_ostream &os) {
  os << "    \"" << label << "\": {\n";
  os << "      \"status\": ";
  printJsonString(dep.status, os);
  os << ",\n      \"completeness\": ";
  printJsonString(stringifyDependenceCompleteness(dep.completeness), os);
  os << ",\n      \"relation\": ";
  printJsonString(dep.relationText, os);
  os << ",\n      \"warnings\": [";
  for (auto it = dep.warnings.begin(); it != dep.warnings.end(); ++it) {
    if (it != dep.warnings.begin())
      os << ", ";
    printJsonString(*it, os);
  }
  os << "]\n    }";
}

static void printDependencesJson(const PolyhedralDependenceDiagnostics &deps,
                                 bool computeDeps, llvm::raw_ostream &os) {
  os << "  \"dependences\": {\n";
  os << "    \"enabled\": " << (computeDeps ? "true" : "false");
  if (!computeDeps) {
    os << "\n  },\n";
    return;
  }
  os << ",\n    \"dependence_coverage\": {\n";
  os << "      \"completeness\": ";
  printJsonString(stringifyDependenceCompleteness(deps.coverage.completeness),
                  os);
  os << ",\n      \"reason\": ";
  printJsonString(deps.coverage.reason, os);
  os << ",\n      \"read_instances\": " << deps.coverage.readInstances
     << ",\n      \"converted_read_instances\": "
     << deps.coverage.convertedReadInstances
     << ",\n      \"write_instances\": " << deps.coverage.writeInstances
     << ",\n      \"converted_write_instances\": "
     << deps.coverage.convertedWriteInstances
     << ",\n      \"skipped_instances\": " << deps.coverage.skippedInstances
     << ",\n      \"unsupported_reasons\": {";
  for (auto it = deps.coverage.unsupportedReasons.begin();
       it != deps.coverage.unsupportedReasons.end(); ++it) {
    if (it != deps.coverage.unsupportedReasons.begin())
      os << ", ";
    printJsonString(it->first, os);
    os << ": " << it->second;
  }
  os << "}\n    },\n";
  printDependenceResultJson("raw", deps.raw, os);
  os << ",\n";
  printDependenceResultJson("war", deps.war, os);
  os << ",\n";
  printDependenceResultJson("waw", deps.waw, os);
  os << "\n  },\n";
}

} // namespace

void polyhedral::dumpPolyhedralScopHuman(const PolyhedralScop &scop,
                                         bool withDfg, bool computeDeps,
                                         llvm::raw_ostream &os) {
  os << "streamhls-dump-polyhedral-info\n";
  os << "  function: " << scop.functionName << "\n";
  os << "  stage: " << scop.stageName << "\n";
  os << "  grouping_mode: " << scop.groupingMode << "\n";
  os << "  affine.for: " << scop.affineForCount << "\n";
  os << "  affine.load: " << scop.affineLoadCount << "\n";
  os << "  affine.store: " << scop.affineStoreCount << "\n";
  os << "  statement_count: " << scop.statements.size() << "\n";
  os << "  access_instance_count: " << scop.accessInstances.size() << "\n";
  os << "  original_access_count: " << scop.originalAccesses.size() << "\n";
  os << "  memref_count: " << scop.memrefs.size() << "\n";
  os << "  write_rooted_stmts: " << scop.writeRootedStmtCount << "\n";
  os << "  affine_block_stmts: " << scop.affineBlockStmtCount << "\n";
  os << "  access_centric_stmts: " << scop.accessCentricStmtCount << "\n";
  os << "  with-dfg: " << (withDfg ? "requested" : "false") << "\n";
  os << "  compute-deps: " << (computeDeps ? "requested" : "false") << "\n";
  os << "  flow-smoke: " << scop.flowSmokeStatus << "\n";
  os << "  isl-smoke: " << getISLSmokeString() << "\n";

  os << "  input_pipeline:\n";
  os << "    source_kind: " << scop.sourceKind << "\n";
  os << "    prep_pipeline: "
     << (scop.prepPipeline.empty() ? "<none>" : scop.prepPipeline) << "\n";
  os << "    prep_pass_count: " << scop.prepPassCount << "\n";
  os << "    validation_mode: " << scop.validationMode << "\n";

  os << "  isl_conversion:\n";
  os << "    symbols_supported: " << (scop.symbolsSupported ? "true" : "false")
     << "\n";
  os << "    locals_supported: " << (scop.localsSupported ? "true" : "false")
     << "\n";
  os << "    relation_inequalities_supported: "
     << (scop.relationInequalitiesSupported ? "true" : "false") << "\n";
  os << "    guarded_access_supported: "
     << (scop.guardedAccessSupported ? "true" : "false") << "\n";
  os << "    union_kind: " << scop.unionKind << "\n";
  os << "    ctx_mode: " << scop.ctxMode << "\n";
  if (!scop.scopSymbolNames.empty()) {
    os << "    symbol_names:";
    for (const std::string &symbol : scop.scopSymbolNames)
      os << " " << symbol;
    os << "\n";
  }

  os << "  scop_unions:\n";
  os << "    domain: " << scop.unionDomainText << "\n";
  os << "    read: " << scop.readUnionMapText << "\n";
  os << "    write: " << scop.writeUnionMapText << "\n";
  os << "    schedule: " << scop.scheduleUnionMapText << "\n";
  os << "    isl_domain: " << scop.islUnionDomainText << "\n";
  os << "    isl_read: " << scop.islReadUnionMapText << "\n";
  os << "    isl_write: " << scop.islWriteUnionMapText << "\n";
  os << "    isl_schedule: " << scop.islScheduleUnionMapText << "\n";
  os << "    entries: domain=" << scop.islUnionDomainEntries
     << " read=" << scop.islUnionReadEntries
     << " write=" << scop.islUnionWriteEntries
     << " schedule=" << scop.islUnionScheduleEntries << "\n";
  os << "    skipped: " << scop.islUnionSkipped << "\n";
  os << "    skipped_reasons:";
  if (scop.islUnionSkippedReasons.empty())
    os << " <none>";
  else {
    for (const std::string &reason : scop.islUnionSkippedReasons)
      os << " " << reason;
  }
  os << "\n";

  if (!scop.sharedLoadDiagnostics.empty()) {
    os << "  shared_load_diagnostics:\n";
    for (const std::string &diag : scop.sharedLoadDiagnostics)
      os << "    " << diag << "\n";
  }

  printCoverageHuman(scop.coverage, os);
  printDependencesHuman(scop.dependences, computeDeps, os);

  if (!scop.memrefs.empty()) {
    os << "  memref-table:\n";
    for (auto pair : llvm::enumerate(scop.memrefs)) {
      os << "    memref#" << pair.index() << " (M" << pair.index() << "): ";
      printMemRef(pair.value(), os);
      os << "\n";
    }
  }

  if (!scop.statements.empty()) {
    os << "  statements:\n";
    for (const auto &stmt : scop.statements) {
      os << "    stmt#" << stmt.stmtId << " " << stmt.name
         << " kind=" << stringifyStatementKind(stmt.kind) << "\n";
      os << "      tuple: " << stmt.domainTupleName << "\n";
      os << "      anchor: ";
      printOp(stmt.anchor, os);
      os << "\n";
      os << "      root: ";
      printOp(stmt.rootOp, os);
      os << "\n";
      os << "      lexical_order: " << stmt.lexicalOrder << "\n";
      os << "      domain: " << stmt.domainText << "\n";
      os << "      isl_domain: " << stmt.islDomainText << "\n";
      os << "      schedule: " << stmt.scheduleText << "\n";
      os << "      isl_schedule: " << stmt.islScheduleText << "\n";
      os << "      internal_ops: ";
      printInternalOps(stmt, os);
      os << "\n";
      os << "      access_instances:";
      for (AccessId instanceId : stmt.accessInstanceIds)
        os << " A" << instanceId;
      os << "\n";
    }
  }

  if (!scop.originalAccesses.empty()) {
    os << "  original_accesses:\n";
    for (const auto &original : scop.originalAccesses) {
      os << "    originalOp#" << original.originalOpId << " kind="
         << stringifyAccessKind(original.kind) << " op=" << original.opName
         << "\n";
      os << "      loc: " << original.locText << "\n";
      os << "      memref#" << original.memrefId << "\n";
      os << "      affine-map: " << original.affineMapText << "\n";
    }
  }

  if (!scop.accessInstances.empty()) {
    os << "  access_instances:\n";
    for (const auto &instance : scop.accessInstances) {
      os << "    instance#" << instance.accessInstanceId << " originalOp#"
         << instance.originalOpId << " stmt#" << instance.stmtId
         << " memref#" << instance.memrefId << " (" << instance.accessTupleName
         << ")"
         << " kind=" << stringifyAccessKind(instance.kind)
         << " guard=" << stringifyGuardKind(instance.guardKind);
      if (instance.isClonedInstance)
        os << " cloned";
      os << "\n";
      os << "      op: ";
      printOp(instance.op, os);
      os << "\n";
      os << "      affine-map: " << instance.affineMapText << "\n";
      os << "      domain: " << instance.domainText << "\n";
      os << "      effective-domain: " << instance.effectiveDomainText << "\n";
      os << "      relation: " << instance.relationText << "\n";
      os << "      isl_relation: " << instance.islRelationText << "\n";
      if (instance.clonedFromAccessInstanceId)
        os << "      cloned_from_instance: "
           << *instance.clonedFromAccessInstanceId << "\n";
    }
  }
}

void polyhedral::dumpPolyhedralScopJson(const PolyhedralScop &scop,
                                        bool withDfg, bool computeDeps,
                                        llvm::raw_ostream &os) {
  os << "{\n";
  os << "  \"pass\": \"streamhls-dump-polyhedral-info\",\n";
  os << "  \"function\": ";
  printJsonString(scop.functionName, os);
  os << ",\n";
  os << "  \"stage\": ";
  printJsonString(scop.stageName, os);
  os << ",\n";
  os << "  \"grouping_mode\": ";
  printJsonString(scop.groupingMode, os);
  os << ",\n";
  os << "  \"affine_for\": " << scop.affineForCount << ",\n";
  os << "  \"affine_load\": " << scop.affineLoadCount << ",\n";
  os << "  \"affine_store\": " << scop.affineStoreCount << ",\n";
  os << "  \"statement_count\": " << scop.statements.size() << ",\n";
  os << "  \"access_instance_count\": " << scop.accessInstances.size()
     << ",\n";
  os << "  \"original_access_count\": " << scop.originalAccesses.size()
     << ",\n";
  os << "  \"memref_count\": " << scop.memrefs.size() << ",\n";
  os << "  \"write_rooted_stmts\": " << scop.writeRootedStmtCount << ",\n";
  os << "  \"affine_block_stmts\": " << scop.affineBlockStmtCount << ",\n";
  os << "  \"access_centric_stmts\": " << scop.accessCentricStmtCount << ",\n";
  os << "  \"with_dfg_requested\": " << (withDfg ? "true" : "false") << ",\n";
  os << "  \"compute_deps_requested\": " << (computeDeps ? "true" : "false")
     << ",\n";
  os << "  \"flow_smoke\": ";
  printJsonString(scop.flowSmokeStatus, os);
  os << ",\n";
  os << "  \"isl_smoke\": ";
  printJsonString(getISLSmokeString(), os);
  os << ",\n";
  os << "  \"input_pipeline\": {\n";
  os << "    \"source_kind\": ";
  printJsonString(scop.sourceKind, os);
  os << ",\n    \"prep_pipeline\": ";
  printJsonString(scop.prepPipeline, os);
  os << ",\n    \"prep_pass_count\": " << scop.prepPassCount
     << ",\n    \"validation_mode\": ";
  printJsonString(scop.validationMode, os);
  os << "\n  },\n";
  os << "  \"isl_conversion\": {\n";
  os << "    \"symbols_supported\": " << (scop.symbolsSupported ? "true" : "false")
     << ",\n    \"locals_supported\": "
     << (scop.localsSupported ? "true" : "false")
     << ",\n    \"relation_inequalities_supported\": "
     << (scop.relationInequalitiesSupported ? "true" : "false")
     << ",\n    \"guarded_access_supported\": "
     << (scop.guardedAccessSupported ? "true" : "false")
     << ",\n    \"union_kind\": ";
  printJsonString(scop.unionKind, os);
  os << ",\n    \"ctx_mode\": ";
  printJsonString(scop.ctxMode, os);
  os << "\n  },\n";
  os << "  \"scop_unions\": {\n";
  os << "    \"domain\": ";
  printJsonString(scop.unionDomainText, os);
  os << ",\n    \"read\": ";
  printJsonString(scop.readUnionMapText, os);
  os << ",\n    \"write\": ";
  printJsonString(scop.writeUnionMapText, os);
  os << ",\n    \"schedule\": ";
  printJsonString(scop.scheduleUnionMapText, os);
  os << ",\n    \"isl_domain\": ";
  printJsonString(scop.islUnionDomainText, os);
  os << ",\n    \"isl_read\": ";
  printJsonString(scop.islReadUnionMapText, os);
  os << ",\n    \"isl_write\": ";
  printJsonString(scop.islWriteUnionMapText, os);
  os << ",\n    \"isl_schedule\": ";
  printJsonString(scop.islScheduleUnionMapText, os);
  os << ",\n    \"entries\": {\"domain\": " << scop.islUnionDomainEntries
     << ", \"read\": " << scop.islUnionReadEntries << ", \"write\": "
     << scop.islUnionWriteEntries << ", \"schedule\": "
     << scop.islUnionScheduleEntries << "}";
  os << ",\n    \"skipped\": " << scop.islUnionSkipped
     << ",\n    \"skipped_reasons\": [";
  for (auto it = scop.islUnionSkippedReasons.begin();
       it != scop.islUnionSkippedReasons.end(); ++it) {
    if (it != scop.islUnionSkippedReasons.begin())
      os << ", ";
    printJsonString(*it, os);
  }
  os << "]\n  },\n";
  os << "  \"shared_load_diagnostics\": [";
  for (auto it = scop.sharedLoadDiagnostics.begin();
       it != scop.sharedLoadDiagnostics.end(); ++it) {
    if (it != scop.sharedLoadDiagnostics.begin())
      os << ", ";
    printJsonString(*it, os);
  }
  os << "],\n";
  printCoverageJson(scop.coverage, os);
  printDependencesJson(scop.dependences, computeDeps, os);
  os << "  \"original_accesses\": [\n";
  for (auto pair : llvm::enumerate(scop.originalAccesses)) {
    const auto &original = pair.value();
    os << "    {\"original_op_id\": " << original.originalOpId
       << ", \"kind\": ";
    printJsonString(stringifyAccessKind(original.kind), os);
    os << ", \"op_name\": ";
    printJsonString(original.opName, os);
    os << ", \"loc\": ";
    printJsonString(original.locText, os);
    os << ", \"memref_id\": " << original.memrefId << ", \"affine_map\": ";
    printJsonString(original.affineMapText, os);
    os << "}";
    if (pair.index() + 1 != scop.originalAccesses.size())
      os << ",";
    os << "\n";
  }
  os << "  ],\n";
  os << "  \"statements\": [\n";
  for (auto pair : llvm::enumerate(scop.statements)) {
    const auto &stmt = pair.value();
    os << "    {\"stmt_id\": " << stmt.stmtId << ", \"name\": ";
    printJsonString(stmt.name, os);
    os << ", \"tuple\": ";
    printJsonString(stmt.domainTupleName, os);
    os << ", \"kind\": ";
    printJsonString(stringifyStatementKind(stmt.kind), os);
    os << ", \"lexical_order\": " << stmt.lexicalOrder << ", \"domain\": ";
    printJsonString(stmt.domainText, os);
    os << ", \"isl_domain\": ";
    printJsonString(stmt.islDomainText, os);
    os << ", \"schedule\": ";
    printJsonString(stmt.scheduleText, os);
    os << ", \"isl_schedule\": ";
    printJsonString(stmt.islScheduleText, os);
    os << ", \"internal_op_count\": " << stmt.internalOps.size();
    os << ", \"access_instances\": [";
    for (auto instanceIt = stmt.accessInstanceIds.begin();
         instanceIt != stmt.accessInstanceIds.end(); ++instanceIt) {
      if (instanceIt != stmt.accessInstanceIds.begin())
        os << ", ";
      os << *instanceIt;
    }
    os << "]}";
    if (pair.index() + 1 != scop.statements.size())
      os << ",";
    os << "\n";
  }
  os << "  ],\n";
  os << "  \"access_instances\": [\n";
  for (auto pair : llvm::enumerate(scop.accessInstances)) {
    const auto &instance = pair.value();
    os << "    {\"access_instance_id\": " << instance.accessInstanceId
       << ", \"original_op_id\": " << instance.originalOpId
       << ", \"stmt_id\": " << instance.stmtId
       << ", \"memref_id\": " << instance.memrefId << ", \"memref_tuple\": ";
    printJsonString(instance.accessTupleName, os);
    os << ", \"kind\": ";
    printJsonString(stringifyAccessKind(instance.kind), os);
    os << ", \"guard\": ";
    printJsonString(stringifyGuardKind(instance.guardKind), os);
    os << ", \"is_cloned_instance\": "
       << (instance.isClonedInstance ? "true" : "false");
    if (instance.clonedFromAccessInstanceId)
      os << ", \"cloned_from_access_instance_id\": "
         << *instance.clonedFromAccessInstanceId;
    os << ", \"affine_map\": ";
    printJsonString(instance.affineMapText, os);
    os << ", \"domain\": ";
    printJsonString(instance.domainText, os);
    os << ", \"effective_domain\": ";
    printJsonString(instance.effectiveDomainText, os);
    os << ", \"relation\": ";
    printJsonString(instance.relationText, os);
    os << ", \"isl_relation\": ";
    printJsonString(instance.islRelationText, os);
    os << "}";
    if (pair.index() + 1 != scop.accessInstances.size())
      os << ",";
    os << "\n";
  }
  os << "  ]\n";
  os << "}\n";
}
