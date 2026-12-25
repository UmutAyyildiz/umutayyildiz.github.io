#!/usr/bin/env python3
import csv
import heapq
import math
import os

import numpy as np

import rclpy
from rclpy.node import Node

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from visualization_msgs.msg import MarkerArray


def yaw_from_quat(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(grid_occ, start, goal):
    """Run A* on a 4-neighbor occupancy grid."""
    rows, cols = grid_occ.shape

    def in_bounds(rc):
        row, col = rc
        return 0 <= row < rows and 0 <= col < cols

    if not in_bounds(start) or not in_bounds(goal):
        return []
    if grid_occ[start] == 1 or grid_occ[goal] == 1:
        return []

    open_heap = []
    heapq.heappush(open_heap, (heuristic(start, goal), 0, start))
    came_from = {}
    g_cost = {start: 0}
    visited = set()

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while open_heap:
        _, g_val, current = heapq.heappop(open_heap)
        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        for d_row, d_col in neighbors:
            nxt = (current[0] + d_row, current[1] + d_col)
            if not in_bounds(nxt) or grid_occ[nxt] == 1:
                continue

            new_cost = g_val + 1
            if nxt not in g_cost or new_cost < g_cost[nxt]:
                g_cost[nxt] = new_cost
                came_from[nxt] = current
                score = new_cost + heuristic(nxt, goal)
                heapq.heappush(open_heap, (score, new_cost, nxt))

    return []


class AStarNav(Node):
    def __init__(self):
        super().__init__("astar_nav")

        self.declare_parameter("maze", "basic_maze")
        self.declare_parameter("goal_tolerance", 0.08)
        self.declare_parameter("waypoint_stride", 4)
        self.declare_parameter("publish_hz", 10.0)
        self.declare_parameter("inflate_cells", 2)
        self.declare_parameter("frame_map", "map")
        self.declare_parameter("frame_goal", "map")
        self.declare_parameter("target_window", 12)
        self.declare_parameter("replan_period", 1.0)

        self.maze = str(self.get_parameter("maze").value)
        self.goal_tol = float(self.get_parameter("goal_tolerance").value)
        self.stride = max(1, int(self.get_parameter("waypoint_stride").value))
        self.hz = float(self.get_parameter("publish_hz").value)
        self.inflate = max(0, int(self.get_parameter("inflate_cells").value))
        self.frame_map = str(self.get_parameter("frame_map").value)
        self.frame_goal = str(self.get_parameter("frame_goal").value)
        self.target_window = max(1, int(self.get_parameter("target_window").value))
        self.replan_period_ns = int(float(self.get_parameter("replan_period").value) * 1e9)

        self.map_to_odom_x, self.map_to_odom_y, self.map_to_odom_yaw = self.load_robot_spawn_pose()

        self.map_sub = self.create_subscription(OccupancyGrid, "/map", self.map_cb, 10)
        self.goals_sub = self.create_subscription(MarkerArray, "/goal_points", self.goals_cb, 10)
        self.odom_sub = self.create_subscription(Odometry, "/odom", self.odom_cb, 30)
        self.gt_pose_sub = self.create_subscription(PoseArray, "/ground_truth_pose", self.gt_pose_cb, 30)
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)

        self.timer = self.create_timer(1.0 / self.hz, self.loop)

        self.map_msg = None
        self.grid = None
        self.odom_pose = None
        self.gt_pose = None
        self.goals_world = []
        self.remaining_goal_indices = []
        self.current_goal_idx = None
        self.path_world = []
        self.path_i = 0
        self.have_plan = False
        self.last_plan_time_ns = 0

        self.get_logger().info(
            "AStarNav started. "
            f"Maze={self.maze}, map->odom=({self.map_to_odom_x:.2f}, "
            f"{self.map_to_odom_y:.2f}, {self.map_to_odom_yaw:.2f} rad)"
        )

    def load_robot_spawn_pose(self):
        pkg_share = get_package_share_directory("gazebo_controller")
        poses_file = os.path.join(pkg_share, "sdf", self.maze, "poses.csv")

        try:
            with open(poses_file, "r", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    if row["name"] == "robot":
                        return (
                            float(row["x"]),
                            float(row["y"]),
                            float(row["yaw"]),
                        )
        except Exception as exc:
            self.get_logger().warn(f"Failed to load robot pose from {poses_file}: {exc}")

        return (0.0, 0.0, 0.0)

    def map_cb(self, msg: OccupancyGrid):
        self.map_msg = msg
        width = msg.info.width
        height = msg.info.height
        data = np.array(msg.data, dtype=np.int16).reshape((height, width))

        occ = np.zeros((height, width), dtype=np.uint8)
        occ[data >= 50] = 1
        occ[data == -1] = 1

        if self.inflate > 0:
            occ = self.inflate_grid(occ, self.inflate)

        self.grid = occ

    def odom_cb(self, msg: Odometry):
        self.odom_pose = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            yaw_from_quat(msg.pose.pose.orientation),
        )

    def gt_pose_cb(self, msg: PoseArray):
        if not msg.poses:
            return
        pose = msg.poses[0]
        self.gt_pose = (
            float(pose.position.x),
            float(pose.position.y),
            yaw_from_quat(pose.orientation),
        )

    def inflate_grid(self, occ, cells):
        height, width = occ.shape
        inflated = occ.copy()
        ys, xs = np.where(occ == 1)
        for y_idx, x_idx in zip(ys, xs):
            y0 = max(0, y_idx - cells)
            y1 = min(height - 1, y_idx + cells)
            x0 = max(0, x_idx - cells)
            x1 = min(width - 1, x_idx + cells)
            inflated[y0:y1 + 1, x0:x1 + 1] = 1
        return inflated

    def clear_cell_radius(self, occ, row, col, radius):
        rows, cols = occ.shape
        for rr in range(max(0, row - radius), min(rows, row + radius + 1)):
            for cc in range(max(0, col - radius), min(cols, col + radius + 1)):
                occ[rr, cc] = 0

    def odom_to_map(self, x_odom, y_odom):
        cos_yaw = math.cos(self.map_to_odom_yaw)
        sin_yaw = math.sin(self.map_to_odom_yaw)
        x_map = cos_yaw * x_odom - sin_yaw * y_odom + self.map_to_odom_x
        y_map = sin_yaw * x_odom + cos_yaw * y_odom + self.map_to_odom_y
        return (x_map, y_map)

    def map_to_odom(self, x_map, y_map):
        dx = x_map - self.map_to_odom_x
        dy = y_map - self.map_to_odom_y
        cos_yaw = math.cos(self.map_to_odom_yaw)
        sin_yaw = math.sin(self.map_to_odom_yaw)
        x_odom = cos_yaw * dx + sin_yaw * dy
        y_odom = -sin_yaw * dx + cos_yaw * dy
        return (x_odom, y_odom)

    def convert_point(self, x_val, y_val, target_frame, source_frame):
        if target_frame == source_frame:
            return (x_val, y_val)
        if source_frame == "odom" and target_frame == self.frame_map:
            return self.odom_to_map(x_val, y_val)
        if source_frame == self.frame_map and target_frame == "odom":
            return self.map_to_odom(x_val, y_val)
        self.get_logger().warn(
            f"Unsupported point transform from {source_frame} to {target_frame}."
        )
        return None

    def goals_cb(self, msg: MarkerArray):
        pairs = []
        for marker in msg.markers:
            source_frame = marker.header.frame_id if marker.header.frame_id else self.frame_map
            point = self.convert_point(
                float(marker.pose.position.x),
                float(marker.pose.position.y),
                self.frame_map,
                source_frame,
            )
            if point is None:
                continue
            pairs.append((int(marker.id), float(point[0]), float(point[1])))

        pairs.sort(key=lambda item: item[0])
        points = [(x_val, y_val) for (_, x_val, y_val) in pairs]

        if points == self.goals_world:
            return

        self.goals_world = points
        self.remaining_goal_indices = list(range(len(points)))
        self.current_goal_idx = None
        self.have_plan = False

        if points:
            self.get_logger().info(f"Received {len(points)} goals.")

    def lookup_robot_pose_in_map(self):
        if self.gt_pose is not None:
            return self.gt_pose
        if self.odom_pose is None:
            return None

        x_map, y_map = self.odom_to_map(self.odom_pose[0], self.odom_pose[1])
        yaw_map = normalize_angle(self.odom_pose[2] + self.map_to_odom_yaw)
        return (x_map, y_map, yaw_map)

    def world_to_cell(self, x_val, y_val):
        info = self.map_msg.info
        res = info.resolution
        ox = info.origin.position.x
        oy = info.origin.position.y
        col = int((x_val - ox) / res)
        row = int((y_val - oy) / res)
        return (row, col)

    def cell_to_world(self, row, col):
        info = self.map_msg.info
        res = info.resolution
        ox = info.origin.position.x
        oy = info.origin.position.y
        x_val = ox + (col + 0.5) * res
        y_val = oy + (row + 0.5) * res
        return (x_val, y_val)

    def line_cells(self, start_rc, end_rc):
        row0, col0 = start_rc
        row1, col1 = end_rc
        d_row = abs(row1 - row0)
        d_col = abs(col1 - col0)
        step_row = 1 if row0 < row1 else -1
        step_col = 1 if col0 < col1 else -1
        err = d_col - d_row

        while True:
            yield (row0, col0)
            if row0 == row1 and col0 == col1:
                break
            err2 = 2 * err
            if err2 > -d_row:
                err -= d_row
                col0 += step_col
            if err2 < d_col:
                err += d_col
                row0 += step_row

    def has_line_of_sight(self, start_xy, end_xy):
        if self.grid is None or self.map_msg is None:
            return False

        start_rc = self.world_to_cell(start_xy[0], start_xy[1])
        end_rc = self.world_to_cell(end_xy[0], end_xy[1])
        rows, cols = self.grid.shape

        for row, col in self.line_cells(start_rc, end_rc):
            if not (0 <= row < rows and 0 <= col < cols):
                return False
            if self.grid[row, col] == 1:
                return False
        return True

    def select_target_waypoint(self, robot_xy):
        if not self.path_world:
            return None

        best_idx = self.path_i
        last_idx = min(len(self.path_world) - 1, self.path_i + self.target_window)
        for idx in range(self.path_i, last_idx + 1):
            if self.has_line_of_sight(robot_xy, self.path_world[idx]):
                best_idx = idx
            else:
                break

        self.path_i = best_idx
        return self.path_world[self.path_i]

    def plan_to_current_goal(self, robot_xy):
        if self.map_msg is None or self.grid is None or not self.remaining_goal_indices:
            return False

        start_row, start_col = self.world_to_cell(robot_xy[0], robot_xy[1])
        candidates = sorted(
            self.remaining_goal_indices,
            key=lambda idx: math.hypot(
                self.goals_world[idx][0] - robot_xy[0],
                self.goals_world[idx][1] - robot_xy[1],
            ),
        )

        for goal_idx in candidates:
            goal_x, goal_y = self.goals_world[goal_idx]
            goal_row, goal_col = self.world_to_cell(goal_x, goal_y)

            plan_grid = self.grid.copy()
            self.clear_cell_radius(plan_grid, start_row, start_col, 1)
            self.clear_cell_radius(plan_grid, goal_row, goal_col, 1)

            path_cells = astar(plan_grid, (start_row, start_col), (goal_row, goal_col))
            if not path_cells:
                continue

            path_cells_ds = path_cells[::self.stride]
            if path_cells_ds[-1] != path_cells[-1]:
                path_cells_ds.append(path_cells[-1])

            self.path_world = [self.cell_to_world(row, col) for (row, col) in path_cells_ds]

            # Keep the path dense so the robot rounds corners instead of
            # cutting across them. Only drop waypoints that are effectively
            # identical to the current robot position.
            min_progress_dist = max(self.goal_tol * 0.5, 0.03)
            while len(self.path_world) > 1:
                first_x, first_y = self.path_world[0]
                if math.hypot(first_x - robot_xy[0], first_y - robot_xy[1]) >= min_progress_dist:
                    break
                self.path_world.pop(0)

            self.path_i = 0
            self.current_goal_idx = goal_idx
            self.have_plan = True
            self.last_plan_time_ns = self.get_clock().now().nanoseconds

            self.get_logger().info(
                f"Planned path to goal {goal_idx + 1} with {len(self.path_world)} waypoints."
            )
            return True

        self.get_logger().error("A*: no reachable goal found from the current pose.")
        return False

    def publish_goal_pose(self, x_map, y_map, yaw_map=0.0):
        if self.frame_goal == self.frame_map:
            x_goal = x_map
            y_goal = y_map
            yaw_goal = yaw_map
        elif self.frame_goal == "odom":
            x_goal, y_goal = self.map_to_odom(x_map, y_map)
            yaw_goal = normalize_angle(yaw_map - self.map_to_odom_yaw)
        else:
            self.get_logger().warn(f"Unsupported goal frame: {self.frame_goal}")
            return

        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_goal
        msg.pose.position.x = float(x_goal)
        msg.pose.position.y = float(y_goal)
        msg.pose.position.z = 0.0

        msg.pose.orientation.w = math.cos(yaw_goal * 0.5)
        msg.pose.orientation.z = math.sin(yaw_goal * 0.5)

        self.goal_pub.publish(msg)

    def loop(self):
        pose = self.lookup_robot_pose_in_map()
        if pose is None or self.map_msg is None or self.grid is None:
            return

        if not self.remaining_goal_indices:
            return

        robot_x, robot_y, _ = pose

        if not self.have_plan:
            if not self.plan_to_current_goal((robot_x, robot_y)):
                return
        else:
            now_ns = self.get_clock().now().nanoseconds
            if now_ns - self.last_plan_time_ns >= self.replan_period_ns:
                if not self.plan_to_current_goal((robot_x, robot_y)):
                    return

        wp_x, wp_y = self.path_world[self.path_i]
        waypoint_distance = math.hypot(wp_x - robot_x, wp_y - robot_y)

        if waypoint_distance < self.goal_tol:
            if self.path_i < len(self.path_world) - 1:
                self.path_i += 1
            else:
                reached_goal = self.current_goal_idx
                self.get_logger().info(f"Reached goal {reached_goal + 1}.")
                self.remaining_goal_indices.remove(reached_goal)
                self.current_goal_idx = None
                self.have_plan = False
                return

        target_wp = self.select_target_waypoint((robot_x, robot_y))
        if target_wp is None:
            return

        wp_x, wp_y = target_wp
        yaw_cmd = math.atan2(wp_y - robot_y, wp_x - robot_x)
        self.publish_goal_pose(wp_x, wp_y, yaw_map=yaw_cmd)


def main(args=None):
    rclpy.init(args=args)
    node = AStarNav()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
