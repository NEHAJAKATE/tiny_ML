#ifndef TINYML_INFERENCE_H_
#define TINYML_INFERENCE_H_

#ifdef __cplusplus
extern "C" {
#endif

// Initialize TFLite Micro framework and load the model
bool tinyml_init(void);

// Run inference
// Input: 6 floats [X, Y, Z, Roll, Pitch, Yaw]
// Output: 6 floats [J1, J2, J3, J4, J5, J6]
bool tinyml_predict(const float* input_pose, float* output_joints);

#ifdef __cplusplus
}
#endif

#endif // TINYML_INFERENCE_H_
