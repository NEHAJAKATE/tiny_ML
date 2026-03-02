idf_component_register(SRCS "main.cpp"
                            "tinyml_inference.cpp"
                            "../model/model_data.cc"
                    INCLUDE_DIRS "." "../model"
                    REQUIRES "tflite-micro")
