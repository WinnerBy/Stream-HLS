#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

const char *polyhedral::stringifyStatementKind(StatementKind kind) {
  switch (kind) {
  case StatementKind::AccessCentric:
    return "access-centric";
  case StatementKind::WriteRooted:
    return "write-rooted";
  case StatementKind::AffineBlock:
    return "affine-block";
  case StatementKind::LoopNest:
    return "loop-nest";
  case StatementKind::DFGNode:
    return "dfg-node";
  case StatementKind::Unknown:
    return "unknown";
  }
  return "unknown";
}
