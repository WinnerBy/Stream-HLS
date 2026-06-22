#include "streamhls/Analysis/Polyhedral/PolyhedralSliceUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/DenseSet.h"

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

namespace {

static bool isAllowedInternalOp(Operation *op) {
  if (isa<affine::AffineApplyOp>(op))
    return true;
  if (isa<arith::ConstantOp, arith::IndexCastOp, arith::ExtSIOp, arith::ExtUIOp,
          arith::TruncIOp, arith::SIToFPOp, arith::FPToSIOp, arith::TruncFOp,
          arith::ExtFOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
          arith::DivSIOp, arith::RemSIOp, arith::AddFOp, arith::SubFOp,
          arith::MulFOp, arith::DivFOp, arith::AndIOp, arith::OrIOp,
          arith::XOrIOp, arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp>(op))
    return true;
  if (auto effect = dyn_cast<MemoryEffectOpInterface>(op)) {
    if (effect.hasEffect<MemoryEffects::Read>() &&
        !effect.hasEffect<MemoryEffects::Write>())
      return isa<affine::AffineLoadOp>(op);
  }
  return false;
}

static bool isTerminalSliceValue(Value value) {
  if (!value)
    return true;
  if (value.isa<BlockArgument>())
    return true;
  if (isa<BaseMemRefType>(value.getType()))
    return true;
  return false;
}

} // namespace

BackwardSliceResult
polyhedral::collectConservativeBackwardSlice(affine::AffineStoreOp storeOp) {
  BackwardSliceResult result;
  Block *block = storeOp->getBlock();
  DenseSet<Value> visited;
  SmallVector<Value, 8> worklist;
  worklist.push_back(storeOp.getValue());

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (visited.contains(value))
      continue;
    visited.insert(value);
    if (isTerminalSliceValue(value))
      continue;

    Operation *defOp = value.getDefiningOp();
    if (!defOp)
      return result;

    if (defOp->getBlock() != block)
      return result;

    if (auto loadOp = dyn_cast<affine::AffineLoadOp>(defOp)) {
      result.loadOps.push_back(loadOp.getOperation());
      continue;
    }

    if (!isAllowedInternalOp(defOp))
      return result;

    result.internalOps.push_back(defOp);
    for (Value operand : defOp->getOperands()) {
      if (!visited.contains(operand))
        worklist.push_back(operand);
    }
  }

  result.success = true;
  return result;
}
