-- Copyright 2016 The Cartographer Authors
-- Licensed under the Apache License, Version 2.0:
-- https://www.apache.org/licenses/LICENSE-2.0
-- Distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
-- RELLIS-3D official Cartographer configuration, revision
-- 27c15c92fa43ab221508add8597bdc0517a0cccb, Apache-2.0.
-- https://github.com/unmannedlab/cartographer/blob/main/cart_config/config/warthog_3d_ouster.lua
-- Adaptation: no ROS options; retain every scan as a node for exact accumulation.
-- All points retain their scan header time, as in the official ROS bridge.
include "map_builder.lua"
include "trajectory_builder.lua"

TRAJECTORY_BUILDER_3D.num_accumulated_range_data = 1
TRAJECTORY_BUILDER_3D.submaps.num_range_data = 30
TRAJECTORY_BUILDER_3D.submaps.high_resolution_max_range = 40
TRAJECTORY_BUILDER_3D.ceres_scan_matcher.rotation_weight = 4e2
TRAJECTORY_BUILDER_3D.ceres_scan_matcher.translation_weight = 15
TRAJECTORY_BUILDER_3D.use_online_correlative_scan_matching = true
TRAJECTORY_BUILDER_3D.motion_filter.max_time_seconds = 0
TRAJECTORY_BUILDER_3D.motion_filter.max_distance_meters = 0
TRAJECTORY_BUILDER_3D.motion_filter.max_angle_radians = 0

MAP_BUILDER.use_trajectory_builder_3d = true
MAP_BUILDER.num_background_threads = 7
POSE_GRAPH.optimize_every_n_nodes = 5120
POSE_GRAPH.optimization_problem.log_solver_summary = true
POSE_GRAPH.optimization_problem.ceres_solver_options.max_num_iterations = 1000
POSE_GRAPH.optimization_problem.huber_scale = 5e2
POSE_GRAPH.global_sampling_ratio = 0.003
POSE_GRAPH.constraint_builder.min_score = 0.50
POSE_GRAPH.constraint_builder.global_localization_min_score = 0.55

return {map_builder = MAP_BUILDER, trajectory_builder = TRAJECTORY_BUILDER}
