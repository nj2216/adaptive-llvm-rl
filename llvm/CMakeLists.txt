find_package(LLVM REQUIRED CONFIG)

if(NOT LLVM_PACKAGE_VERSION VERSION_EQUAL "18.1.3")
  message(
    FATAL_ERROR
      "AMO-LLVM requires LLVM 18.1.3, found ${LLVM_PACKAGE_VERSION}"
  )
endif()

list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(AddLLVM)

add_definitions(${LLVM_DEFINITIONS})
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})

add_llvm_pass_plugin(AmoFeatures feature_extractor.cpp)

target_compile_features(AmoFeatures PRIVATE cxx_std_17)
set_target_properties(
  AmoFeatures
  PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)
