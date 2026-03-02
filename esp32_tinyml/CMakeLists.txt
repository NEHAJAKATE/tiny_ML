cmake_minimum_required(VERSION 3.16)

# We normally include the tflite-micro component here, but for this Python structure 
# we are preparing the exact folder structure needed by esp-idf standard project

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(hexareach_tinyml)
