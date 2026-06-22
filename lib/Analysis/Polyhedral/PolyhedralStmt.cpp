#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

const char *polyhedral::stringifyStmtKind(StmtKind kind) {
  switch (kind) {
  case StmtKind::AccessCentric:
    return "access-centric";
  case StmtKind::LoopNest:
    return "loop-nest";
  case StmtKind::DFGNode:
    return "dfg-node";
  case StmtKind::Unknown:
    return "unknown";
  }
  return "unknown";
}
