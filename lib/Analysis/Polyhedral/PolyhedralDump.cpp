#include "streamhls/Analysis/Polyhedral/PolyhedralDump.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"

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
  os << "  access_count: " << scop.accesses.size() << "\n";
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
      os << "      accesses:";
      for (AccessId accessId : stmt.accessIds)
        os << " access#" << accessId;
      os << "\n";
    }
  }

  if (!scop.accesses.empty()) {
    os << "  accesses:\n";
    for (const auto &access : scop.accesses) {
      os << "    access#" << access.accessId << " stmt#" << access.stmtId
         << " memref#" << access.memrefId << " (" << access.accessTupleName
         << ")"
         << " kind=" << stringifyAccessKind(access.kind)
         << " guard=" << stringifyGuardKind(access.guardKind) << "\n";
      os << "      op: ";
      printOp(access.op, os);
      os << "\n";
      os << "      original_op_id: " << access.originalOpId << "\n";
      os << "      access_instance_id: " << access.accessInstanceId << "\n";
      os << "      affine-map: " << access.affineMapText << "\n";
      os << "      domain: " << access.domainText << "\n";
      os << "      effective-domain: " << access.effectiveDomainText << "\n";
      os << "      relation: " << access.relationText << "\n";
      os << "      isl_relation: " << access.islRelationText << "\n";
      if (!access.sharedLoadDiagnostic.empty())
        os << "      shared_load_diagnostic: " << access.sharedLoadDiagnostic
           << "\n";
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
  os << "  \"access_count\": " << scop.accesses.size() << ",\n";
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
    os << ", \"accesses\": [";
    for (auto accessIt = stmt.accessIds.begin();
         accessIt != stmt.accessIds.end(); ++accessIt) {
      if (accessIt != stmt.accessIds.begin())
        os << ", ";
      os << *accessIt;
    }
    os << "]}";
    if (pair.index() + 1 != scop.statements.size())
      os << ",";
    os << "\n";
  }
  os << "  ],\n";
  os << "  \"accesses\": [\n";
  for (auto pair : llvm::enumerate(scop.accesses)) {
    const auto &access = pair.value();
    os << "    {\"access_id\": " << access.accessId
       << ", \"stmt_id\": " << access.stmtId
       << ", \"memref_id\": " << access.memrefId << ", \"memref_tuple\": ";
    printJsonString(access.accessTupleName, os);
    os << ", \"kind\": ";
    printJsonString(stringifyAccessKind(access.kind), os);
    os << ", \"guard\": ";
    printJsonString(stringifyGuardKind(access.guardKind), os);
    os << ", \"original_op_id\": " << access.originalOpId
       << ", \"access_instance_id\": " << access.accessInstanceId;
    os << ", \"affine_map\": ";
    printJsonString(access.affineMapText, os);
    os << ", \"domain\": ";
    printJsonString(access.domainText, os);
    os << ", \"effective_domain\": ";
    printJsonString(access.effectiveDomainText, os);
    os << ", \"relation\": ";
    printJsonString(access.relationText, os);
    os << ", \"isl_relation\": ";
    printJsonString(access.islRelationText, os);
    os << ", \"shared_load_diagnostic\": ";
    printJsonString(access.sharedLoadDiagnostic, os);
    os << "}";
    if (pair.index() + 1 != scop.accesses.size())
      os << ",";
    os << "\n";
  }
  os << "  ]\n";
  os << "}\n";
}
