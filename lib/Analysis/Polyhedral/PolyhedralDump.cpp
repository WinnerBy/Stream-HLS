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

} // namespace

void polyhedral::dumpPolyhedralScopHuman(const PolyhedralScop &scop,
                                         bool withDfg, bool computeDeps,
                                         llvm::raw_ostream &os) {
  os << "streamhls-dump-polyhedral-info\n";
  os << "  function: " << scop.functionName << "\n";
  os << "  stage: " << scop.stageName << "\n";
  os << "  polyhedral-mode: " << scop.groupingMode << "\n";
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
  os << "  isl-smoke: " << getISLSmokeString() << "\n";

  if (!scop.memrefs.empty()) {
    os << "  memref-table:\n";
    for (auto pair : llvm::enumerate(scop.memrefs)) {
      os << "    memref#" << pair.index() << ": ";
      printMemRef(pair.value(), os);
      os << "\n";
    }
  }

  if (!scop.statements.empty()) {
    os << "  statements:\n";
    for (const auto &stmt : scop.statements) {
      os << "    stmt#" << stmt.stmtId << " " << stmt.name
         << " kind=" << stringifyStatementKind(stmt.kind) << "\n";
      os << "      anchor: ";
      printOp(stmt.anchor, os);
      os << "\n";
      os << "      root: ";
      printOp(stmt.rootOp, os);
      os << "\n";
      os << "      lexical_order: " << stmt.lexicalOrder << "\n";
      os << "      domain: " << stmt.domainText << "\n";
      os << "      schedule: " << stmt.scheduleText << "\n";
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
         << " memref#" << access.memrefId
         << " kind=" << stringifyAccessKind(access.kind)
         << " guard=" << stringifyGuardKind(access.guardKind) << "\n";
      os << "      op: ";
      printOp(access.op, os);
      os << "\n";
      os << "      affine-map: " << access.affineMapText << "\n";
      os << "      domain: " << access.domainText << "\n";
      os << "      effective-domain: " << access.effectiveDomainText << "\n";
      os << "      relation: " << access.relationText << "\n";
      os << "      isl-relation: " << access.islRelationText << "\n";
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
  os << "  \"polyhedral_mode\": ";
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
  os << "  \"isl_smoke\": ";
  printJsonString(getISLSmokeString(), os);
  os << ",\n";
  os << "  \"statements\": [\n";
  for (auto pair : llvm::enumerate(scop.statements)) {
    const auto &stmt = pair.value();
    os << "    {\"stmt_id\": " << stmt.stmtId << ", \"name\": ";
    printJsonString(stmt.name, os);
    os << ", \"kind\": ";
    printJsonString(stringifyStatementKind(stmt.kind), os);
    os << ", \"lexical_order\": " << stmt.lexicalOrder << ", \"domain\": ";
    printJsonString(stmt.domainText, os);
    os << ", \"schedule\": ";
    printJsonString(stmt.scheduleText, os);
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
       << ", \"memref_id\": " << access.memrefId << ", \"kind\": ";
    printJsonString(stringifyAccessKind(access.kind), os);
    os << ", \"guard\": ";
    printJsonString(stringifyGuardKind(access.guardKind), os);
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
    os << "}";
    if (pair.index() + 1 != scop.accesses.size())
      os << ",";
    os << "\n";
  }
  os << "  ]\n";
  os << "}\n";
}
