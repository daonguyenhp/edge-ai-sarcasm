# Top-level ESP-IDF project (không dùng idf_component_register ở đây —
# file đó chỉ nằm trong main/CMakeLists.txt).
cmake_minimum_required(VERSION 3.16)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(esp32_sarcasm)
