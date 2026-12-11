#include <cstdint>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <string>

using namespace llvm;

namespace {

cl::opt<std::string> FeatureOutput(
    "amo-features-output",
    cl::desc("JSON output path for AMO LLVM features; '-' writes to stdout"),
    cl::init("-"));

double safeRatio(std::uint64_t numerator, std::uint64_t denominator) {
  return denominator == 0 ? 0.0
                          : static_cast<double>(numerator) /
                                static_cast<double>(denominator);
}

struct ModuleFeatures {
  std::uint64_t instructions = 0;
  std::uint64_t basicBlocks = 0;
  std::uint64_t functions = 0;
  std::uint64_t loops = 0;
  std::uint64_t loopDepthSum = 0;
  std::uint64_t maximumLoopDepth = 0;
  std::uint64_t cfgEdges = 0;
  std::uint64_t branches = 0;
  std::uint64_t conditionalBranches = 0;
  std::uint64_t unconditionalBranches = 0;
  std::uint64_t loads = 0;
  std::uint64_t stores = 0;
  std::uint64_t allocas = 0;
  std::uint64_t arithmetic = 0;
  std::uint64_t comparisons = 0;
  std::uint64_t phis = 0;
  std::uint64_t calls = 0;
  std::uint64_t vectorInstructions = 0;
  std::uint64_t integerInstructions = 0;
  std::uint64_t floatingPointInstructions = 0;
};

json::Object toJson(StringRef moduleName, StringRef sourceFile,
                    const ModuleFeatures &F) {
  json::Object object{
      {"schema_version", 1},
      {"module_name", moduleName.str()},
      {"source_file", sourceFile.str()},
      {"instruction_count", static_cast<double>(F.instructions)},
      {"basic_block_count", static_cast<double>(F.basicBlocks)},
      {"defined_function_count", static_cast<double>(F.functions)},
      {"loop_count", static_cast<double>(F.loops)},
      {"average_loop_depth", safeRatio(F.loopDepthSum, F.loops)},
      {"maximum_loop_depth", static_cast<double>(F.maximumLoopDepth)},
      {"cfg_edge_count", static_cast<double>(F.cfgEdges)},
      {"branch_count", static_cast<double>(F.branches)},
      {"conditional_branch_count",
       static_cast<double>(F.conditionalBranches)},
      {"unconditional_branch_count",
       static_cast<double>(F.unconditionalBranches)},
      {"load_count", static_cast<double>(F.loads)},
      {"store_count", static_cast<double>(F.stores)},
      {"alloca_count", static_cast<double>(F.allocas)},
      {"arithmetic_count", static_cast<double>(F.arithmetic)},
      {"comparison_count", static_cast<double>(F.comparisons)},
      {"phi_count", static_cast<double>(F.phis)},
      {"call_count", static_cast<double>(F.calls)},
      {"vector_instruction_count",
       static_cast<double>(F.vectorInstructions)},
      {"integer_instruction_count",
       static_cast<double>(F.integerInstructions)},
      {"floating_point_instruction_count",
       static_cast<double>(F.floatingPointInstructions)},
      {"average_block_size", safeRatio(F.instructions, F.basicBlocks)},
      {"memory_ratio",
       safeRatio(F.loads + F.stores, F.instructions)},
      {"branch_ratio", safeRatio(F.branches, F.instructions)}};
  return object;
}

class AmoFeatureExtractor : public PassInfoMixin<AmoFeatureExtractor> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    ModuleFeatures features;
    auto &FAM =
        MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();

    for (Function &function : M) {
      if (function.isDeclaration()) {
        continue;
      }

      ++features.functions;
      const LoopInfo &loopInfo =
          FAM.getResult<LoopAnalysis>(function);
      for (Loop *loop : loopInfo.getLoopsInPreorder()) {
        const unsigned depth = loop->getLoopDepth();
        ++features.loops;
        features.loopDepthSum += depth;
        features.maximumLoopDepth =
            std::max(features.maximumLoopDepth,
                     static_cast<std::uint64_t>(depth));
      }

      for (BasicBlock &block : function) {
        ++features.basicBlocks;
        for (const BasicBlock *successor : successors(&block)) {
          (void)successor;
          ++features.cfgEdges;
        }

        for (Instruction &instruction : block) {
          ++features.instructions;
          const Type *instructionType = instruction.getType();
          if (instructionType->isVectorTy()) {
            ++features.vectorInstructions;
          }
          if (instructionType->isIntegerTy()) {
            ++features.integerInstructions;
          }
          if (instructionType->isFloatingPointTy()) {
            ++features.floatingPointInstructions;
          }

          if (isa<LoadInst>(instruction)) {
            ++features.loads;
          }
          if (isa<StoreInst>(instruction)) {
            ++features.stores;
          }
          if (isa<AllocaInst>(instruction)) {
            ++features.allocas;
          }
          if (isa<BinaryOperator>(instruction) ||
              isa<UnaryOperator>(instruction)) {
            ++features.arithmetic;
          }
          if (isa<CmpInst>(instruction)) {
            ++features.comparisons;
          }
          if (isa<PHINode>(instruction)) {
            ++features.phis;
          }
          if (isa<CallBase>(instruction)) {
            ++features.calls;
          }
          if (const auto *branch =
                  dyn_cast<BranchInst>(&instruction)) {
            ++features.branches;
            if (branch->isConditional()) {
              ++features.conditionalBranches;
            } else {
              ++features.unconditionalBranches;
            }
          }
        }
      }
    }

    json::Object output =
        toJson(M.getName(), M.getSourceFileName(), features);
    std::string serialized;
    raw_string_ostream serializedStream(serialized);
    serializedStream << json::Value(std::move(output));
    serializedStream.flush();

    if (FeatureOutput == "-") {
      outs() << serialized << "\n";
    } else {
      const std::string temporaryPath = FeatureOutput + ".tmp";
      std::error_code error;
      raw_fd_ostream destination(temporaryPath, error,
                                  sys::fs::OF_Text);
      if (error) {
        report_fatal_error(Twine("cannot write AMO feature JSON to '") +
                           temporaryPath + "': " + error.message());
      }
      destination << serialized << "\n";
      destination.flush();
      destination.close();
      if (destination.has_error()) {
        sys::fs::remove(temporaryPath);
        report_fatal_error(Twine("failed while writing AMO feature JSON to '") +
                           temporaryPath + "'");
      }
      error = sys::fs::rename(temporaryPath, FeatureOutput);
      if (error) {
        sys::fs::remove(temporaryPath);
        report_fatal_error(Twine("failed to commit AMO feature JSON to '") +
                           FeatureOutput + "'");
      }
    }

    return PreservedAnalyses::all();
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK LLVM_ATTRIBUTE_VISIBILITY_DEFAULT
PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {
      LLVM_PLUGIN_API_VERSION,
      "AmoFeatureExtractor",
      LLVM_VERSION_STRING,
      [](PassBuilder &builder) {
        builder.registerPipelineParsingCallback(
            [](StringRef pipeline, ModulePassManager &manager,
               ArrayRef<PassBuilder::PipelineElement>) {
              if (pipeline == "amo-features") {
                manager.addPass(AmoFeatureExtractor());
                return true;
              }
              return false;
            });
      }};
}
