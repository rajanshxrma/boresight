include(FetchContent)

set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.15.2
)
FetchContent_MakeAvailable(googletest)

function(boresight_add_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE boresight_core GTest::gtest_main)
    boresight_set_warnings(${name})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

foreach(t
    test_se3
    test_homography
    test_metrics
    test_intrinsics_solver
    test_extrinsic_solver
)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${t}.cpp)
        boresight_add_test(${t})
    endif()
endforeach()
