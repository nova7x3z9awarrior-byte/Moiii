cmake_minimum_required(VERSION 3.22.1)
project(musicspeed_dsp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(oboe REQUIRED CONFIG)
find_library(log-lib log)
find_library(android-lib android)

add_library(musicspeed_dsp SHARED
    dsp/TimePitchProcessor.cpp
    dsp/EffectsChain.cpp
    audio/OboeAudioEngine.cpp
    jni/JniBridge.cpp
)

target_include_directories(musicspeed_dsp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

# Keep STFT / spectral DSP fast in both Debug and Release APKs while preserving IEEE finite/NaN safety.
target_compile_options(musicspeed_dsp PRIVATE
    -O3
    -fno-math-errno
)

target_link_libraries(musicspeed_dsp
    oboe::oboe
    ${log-lib}
    ${android-lib}
    m
)
