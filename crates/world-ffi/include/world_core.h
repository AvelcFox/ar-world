#ifndef WORLD_CORE_H
#define WORLD_CORE_H

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct WorldHandle WorldHandle;

typedef enum SurfaceType {
    SURFACE_UNKNOWN = 0,
    SURFACE_FLOOR = 1,
    SURFACE_CURB = 2,
    SURFACE_STAIRS = 3,
    SURFACE_RAMP = 4,
    SURFACE_WALL = 5,
    SURFACE_OBSTACLE = 6,
} SurfaceType;

typedef enum StepStatus {
    STEP_ALLOWED = 0,
    STEP_BLOCKED_UNKNOWN = 1,
    STEP_BLOCKED_WALL = 2,
    STEP_BLOCKED_STEEP = 3,
    STEP_BLOCKED_DYNAMIC = 4,
} StepStatus;

typedef struct WorldConfig {
    float map_size_m;
    float cell_resolution_m;
    float min_floor_confidence;
    float eye_height_m;
    double perception_interval_s;
} WorldConfig;

typedef struct Pose6DoF {
    float position[3];
    float rotation[4];
    float linear_velocity[3];
    double timestamp_s;
} Pose6DoF;

typedef struct CameraIntrinsics {
    float fx;
    float fy;
    float cx;
    float cy;
    uint32_t width;
    uint32_t height;
} CameraIntrinsics;

typedef struct ImuSample {
    float accel[3];
    float gyro[3];
    double timestamp_s;
} ImuSample;

typedef struct FloorLayer {
    float height_m;
    float normal_x;
    float normal_y;
    float normal_z;
    SurfaceType surface;
    float confidence;
    float last_seen_s;
} FloorLayer;

typedef struct FloorQueryResult {
    bool found;
    float min_safe_y;
    float normal_x;
    float normal_y;
    float normal_z;
    SurfaceType surface;
    float confidence;
} FloorQueryResult;

typedef struct StepResolution {
    StepStatus status;
    float resolved_pos[3];
    SurfaceType surface;
    float floor_confidence;
    bool requires_drop_down;
} StepResolution;

typedef struct DynamicObstacle {
    uint32_t id;
    float pos[3];
    float velocity[3];
    float radius_m;
    float height_m;
    uint8_t class_id;
} DynamicObstacle;

typedef struct Breadcrumb {
    float pos[3];
    float timestamp_s;
} Breadcrumb;

typedef struct WorldMapStats {
    uint32_t floor_cells;
    uint32_t multi_layer_cells;
    uint32_t wall_cells;
    uint32_t voxel_count;
} WorldMapStats;

WorldHandle *world_create_default(void);
WorldHandle *world_create_with_config(WorldConfig config);
void world_destroy(WorldHandle *handle);

void world_push_imu(WorldHandle *handle, ImuSample sample);
void world_push_external_pose(WorldHandle *handle, Pose6DoF pose);
void world_push_frame(WorldHandle *handle,
                      const uint8_t *gray_ptr,
                      size_t gray_len,
                      CameraIntrinsics intrinsics,
                      double timestamp_s);
void world_push_gray_frame(WorldHandle *handle,
                           const uint8_t *gray_ptr,
                           size_t gray_len,
                           CameraIntrinsics intrinsics,
                           double timestamp_s);
size_t world_push_depth_frame(WorldHandle *handle,
                              const float *depth_ptr,
                              size_t depth_len,
                              CameraIntrinsics intrinsics,
                              double timestamp_s,
                              size_t stride);

Pose6DoF world_get_pose(const WorldHandle *handle);
FloorQueryResult world_query_floor(const WorldHandle *handle, float x, float z, float reference_y);
size_t world_get_layers_at(const WorldHandle *handle,
                           float x,
                           float z,
                           FloorLayer *out_buf,
                           size_t max_count);
StepResolution world_resolve_step(const WorldHandle *handle,
                                  const float current_pos[3],
                                  const float desired_pos[3],
                                  float max_step_up_m,
                                  float agent_radius_m);
float world_query_wall_distance(const WorldHandle *handle, float x, float z);
size_t world_get_dynamic_obstacles(const WorldHandle *handle,
                                   DynamicObstacle *out_buf,
                                   size_t max_count);
size_t world_get_breadcrumbs(const WorldHandle *handle,
                             Breadcrumb *out_buf,
                             size_t max_count);
void world_get_occlusion_dims(const WorldHandle *handle, uint32_t *out_width, uint32_t *out_height);
size_t world_copy_occlusion_depth(const WorldHandle *handle, float *out_depth, size_t max_floats);
WorldMapStats world_get_map_stats(const WorldHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* WORLD_CORE_H */
