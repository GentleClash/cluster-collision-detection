"""
DBSCAN-Enhanced Robot Collision Detection System
"""

import tkinter as tk
from tkinter import ttk
from typing import List, Tuple, Optional

from main import (
    Point, LineSegment, Polygon,
    compute_convex_hull, kmeans_cluster, check_all_hulls_collision
)

# ============================================================================
# KD-TREE IMPLEMENTATION (For Spatial Indexing)
# ============================================================================

class KDNode:
    """Node in a KD-tree."""
    def __init__(self, point: Point, left=None, right=None, axis=0):
        self.point = point
        self.left = left
        self.right = right
        self.axis = axis  # 0 for x, 1 for y


class KDTree:
    """
    KD-Tree for efficient spatial queries.
    Time Complexity: O(n log n) to build, O(log n) average for range queries
    """
    def __init__(self, points: List[Point]):
        self.root = self._build_tree(points, depth=0)
    
    def _build_tree(self, points: List[Point], depth: int) -> Optional[KDNode]:
        """Recursively build KD-tree."""
        if not points:
            return None
        
        # Alternate between x and y axis
        axis = depth % 2
        
        # Sort points by current axis
        if axis == 0:
            points.sort(key=lambda p: p.x)
        else:
            points.sort(key=lambda p: p.y)
        
        # Choose median as pivot
        median_idx = len(points) // 2
        
        # Create node and recursively build subtrees
        return KDNode(
            point=points[median_idx],
            left=self._build_tree(points[:median_idx], depth + 1),
            right=self._build_tree(points[median_idx + 1:], depth + 1),
            axis=axis
        )
    
    def range_query(self, center: Point, radius: float) -> List[Point]:
        """
        Find all points within radius of center.
        Average time: O(log n + k) where k is number of points found
        """
        result = []
        self._range_query_recursive(self.root, center, radius, result)
        return result
    
    def _range_query_recursive(self, node: Optional[KDNode], center: Point, 
                               radius: float, result: List[Point]):
        """Recursive range query helper."""
        if node is None:
            return
        
        # Check if current point is in range
        if center.distance_to(node.point) <= radius:
            result.append(node.point)
        
        # Determine which subtrees to search
        axis = node.axis
        center_coord = center.x if axis == 0 else center.y
        node_coord = node.point.x if axis == 0 else node.point.y
        
        # Check if we need to search left subtree
        if center_coord - radius <= node_coord:
            self._range_query_recursive(node.left, center, radius, result)
        
        # Check if we need to search right subtree
        if center_coord + radius >= node_coord:
            self._range_query_recursive(node.right, center, radius, result)


# ============================================================================
# DBSCAN CLUSTERING ALGORITHM
# ============================================================================

def dbscan_cluster(points: List[Point], eps: float, min_pts: int) -> Tuple[List[List[Point]], List[Point]]:
    """
    DBSCAN clustering algorithm with KD-tree spatial indexing.
    
    Time Complexity: O(n log n) with KD-tree
    
    Args:
        points: List of points to cluster
        eps: Maximum distance between two points to be neighbors (epsilon/radius)
        min_pts: Minimum points to form a dense region
    
    Returns:
        Tuple of (clusters, noise_points)
        - clusters: List of clusters, each containing points
        - noise_points: Points that don't belong to any cluster
    """
    if len(points) < min_pts:
        return [], points
    
    # Build KD-tree for efficient neighbor queries
    kd_tree = KDTree(points.copy())
    
    # Track visited points and cluster assignments
    visited = set()
    cluster_id = {}  # point -> cluster_id
    clusters = []
    current_cluster_id = 0
    
    # Convert points to hashable for set operations
    #point_to_idx = {id(p): i for i, p in enumerate(points)}
    
    def get_neighbors(point: Point) -> List[Point]:
        """Get all neighbors within eps distance using KD-tree."""
        return kd_tree.range_query(point, eps)
    
    def expand_cluster(point: Point, neighbors: List[Point], cluster_id_val: int):
        """Expand cluster from a core point."""
        cluster_id[id(point)] = cluster_id_val
        
        i = 0
        while i < len(neighbors):
            neighbor = neighbors[i]
            neighbor_id = id(neighbor)
            
            if neighbor_id not in visited:
                visited.add(neighbor_id)
                new_neighbors = get_neighbors(neighbor)
                
                # If neighbor is also a core point, add its neighbors
                if len(new_neighbors) >= min_pts:
                    neighbors.extend([n for n in new_neighbors if id(n) not in visited])
            
            # Add to cluster if not already assigned
            if neighbor_id not in cluster_id:
                cluster_id[neighbor_id] = cluster_id_val
            
            i += 1
    
    # Main DBSCAN loop
    for point in points:
        point_id = id(point)
        
        if point_id in visited:
            continue
        
        visited.add(point_id)
        neighbors = get_neighbors(point)
        
        # Check if core point
        if len(neighbors) >= min_pts:
            expand_cluster(point, neighbors, current_cluster_id)
            current_cluster_id += 1
    
    # Organize points into clusters
    cluster_lists = [[] for _ in range(current_cluster_id)]
    noise_points = []
    
    for point in points:
        point_id = id(point)
        if point_id in cluster_id:
            cluster_lists[cluster_id[point_id]].append(point)
        else:
            noise_points.append(point)
    
    # Remove empty clusters
    clusters = [c for c in cluster_lists if c]
    
    return clusters, noise_points


# ============================================================================
# ENHANCED GUI WITH DBSCAN
# ============================================================================

class DBSCANCollisionGUI:
    def __init__(self, root) -> None:
        self.root = root
        self.root.title("DBSCAN + K-Means Robot Collision Detection")
        
        # Application state
        self.obstacle_points = []
        self.convex_hulls = []
        self.path_start = None
        self.path_end = None
        self.collision_points = []
        self.noise_points = []  # For DBSCAN
        
        # Clustering parameters
        self.clustering_method = tk.StringVar(value="kmeans")
        self.num_clusters = 1
        self.eps = 80.0  # DBSCAN epsilon
        self.min_pts = 3  # DBSCAN min_pts
        self.dbscan_failed = False  # Flag for fallback
        
        # Colors
        self.hull_colors = [
            ("#3498db", "#ecf0f1"),  # Blue
            ("#e74c3c", "#fadbd8"),  # Red
            ("#2ecc71", "#d5f4e6"),  # Green
            ("#f39c12", "#fdebd0"),  # Orange
            ("#9b59b6", "#ebdef0"),  # Purple
            ("#1abc9c", "#d1f2eb"),  # Turquoise
            ("#e67e22", "#fae5d3"),  # Dark orange
            ("#34495e", "#d6dbdf"),  # Dark gray
        ]
        
        self.COLOR_OBSTACLE = "#2c3e50"
        self.COLOR_NOISE = "#95a5a6"  # Gray for noise points
        self.COLOR_PATH_SAFE = "#27ae60"
        self.COLOR_PATH_COLLISION = "#e74c3c"
        self.COLOR_COLLISION_POINT = "#e74c3c"
        self.COLOR_BG = "#ffffff"
        self.COLOR_FALLBACK = "#e67e22"  # Orange for fallback hull
        
        self._setup_ui()

    def _setup_ui(self) -> None:
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=tk.W+tk.E+tk.N+tk.S)
        
        # Canvas
        self.canvas = tk.Canvas(
            main_frame, 
            width=900, 
            height=600, 
            bg=self.COLOR_BG,
            highlightthickness=1,
            highlightbackground="#bdc3c7"
        )
        self.canvas.grid(row=0, column=0, columnspan=5, pady=(0, 10))
        
        # Bind mouse events
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Shift-Button-1>", self._on_right_click)
        
        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=1, column=0, columnspan=5, pady=(0, 5))
        
        ttk.Button(
            button_frame, 
            text="Compute Clusters", 
            command=self._compute_hulls
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            button_frame, 
            text="Check Collision", 
            command=self._check_collision
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            button_frame, 
            text="Clear All", 
            command=self._clear_all
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            button_frame, 
            text="Clear Path", 
            command=self._clear_path
        ).pack(side=tk.LEFT, padx=5)
        
        # Clustering method selection
        method_frame = ttk.LabelFrame(main_frame, text="Clustering Method", padding="5")
        method_frame.grid(row=2, column=0, columnspan=5, pady=(5, 5), sticky=tk.W+tk.E)
        
        ttk.Radiobutton(
            method_frame,
            text="K-Means (Manual K)",
            variable=self.clustering_method,
            value="kmeans",
            command=self._on_method_change
        ).pack(side=tk.LEFT, padx=10)
        
        ttk.Radiobutton(
            method_frame,
            text="DBSCAN (Auto-discover clusters with KD-tree)",
            variable=self.clustering_method,
            value="dbscan",
            command=self._on_method_change
        ).pack(side=tk.LEFT, padx=10)
        
        # K-Means controls
        self.kmeans_frame = ttk.LabelFrame(main_frame, text="K-Means Parameters", padding="5")
        self.kmeans_frame.grid(row=3, column=0, columnspan=5, pady=(5, 5), sticky=tk.W+tk.E)
        
        ttk.Label(self.kmeans_frame, text="K (clusters):").pack(side=tk.LEFT, padx=5)
        
        self.cluster_var = tk.IntVar(value=1)
        self.cluster_slider = ttk.Scale(
            self.kmeans_frame,
            from_=1,
            to=10,
            variable=self.cluster_var,
            orient=tk.HORIZONTAL,
            length=200,
            command=self._on_cluster_change
        )
        self.cluster_slider.pack(side=tk.LEFT, padx=5)
        
        self.cluster_label = ttk.Label(self.kmeans_frame, text="K = 1", font=("TkDefaultFont", 10, "bold"))
        self.cluster_label.pack(side=tk.LEFT, padx=5)
        
        # DBSCAN controls
        self.dbscan_frame = ttk.LabelFrame(main_frame, text="DBSCAN Parameters", padding="5")
        self.dbscan_frame.grid(row=4, column=0, columnspan=5, pady=(5, 5), sticky=tk.W+tk.E)
        
        ttk.Label(self.dbscan_frame, text="Epsilon (radius):").pack(side=tk.LEFT, padx=5)
        
        self.eps_var = tk.DoubleVar(value=50.0)
        eps_spinbox = ttk.Spinbox(
            self.dbscan_frame,
            from_=10,
            to=200,
            increment=5,
            textvariable=self.eps_var,
            width=10
        )
        eps_spinbox.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(self.dbscan_frame, text="Min Points:").pack(side=tk.LEFT, padx=15)
        
        self.minpts_var = tk.IntVar(value=3)
        minpts_spinbox = ttk.Spinbox(
            self.dbscan_frame,
            from_=2,
            to=10,
            increment=1,
            textvariable=self.minpts_var,
            width=10
        )
        minpts_spinbox.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(
            self.dbscan_frame,
            text="(Uses KD-tree for O(n log n) neighbor search)",
            foreground="#7f8c8d"
        ).pack(side=tk.LEFT, padx=10)
        
        # Initially hide DBSCAN frame
        self.dbscan_frame.grid_remove()
        
        # Status label
        self.status_label = ttk.Label(
            main_frame, 
            text="Select clustering method | Left-click: Add obstacles | Right-click: Set path",
            relief=tk.SUNKEN,
            padding=5
        )
        self.status_label.grid(row=5, column=0, columnspan=5, pady=(5, 0), sticky=tk.W+tk.E)
        
        # Info label
        info_text = "🎯 Multi-Method Clustering:\n" \
                   "• K-Means: Manual control over number of clusters (fast, predictable)\n" \
                   "• DBSCAN: Auto-discovers clusters using density + KD-tree spatial index (smart, adaptive)\n" \
                   "• Fallback: If DBSCAN clusters still collide, shows single hull for safety"
        info_label = ttk.Label(main_frame, text=info_text, justify=tk.LEFT, foreground="#7f8c8d")
        info_label.grid(row=6, column=0, columnspan=5, pady=(5, 0), sticky=tk.W)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
    
    def _on_method_change(self):
        """Handle clustering method change."""
        method = self.clustering_method.get()
        if method == "kmeans":
            self.kmeans_frame.grid()
            self.dbscan_frame.grid_remove()
        else:
            self.kmeans_frame.grid_remove()
            self.dbscan_frame.grid()
        self.dbscan_failed = False
    
    def _on_cluster_change(self, value):
        """Handle K-means slider change."""
        k = int(float(value))
        self.num_clusters = k
        self.cluster_label.config(text=f"K = {k}")
        
        if self.obstacle_points and self.clustering_method.get() == "kmeans":
            self._compute_hulls(silent=True)
    
    def _on_left_click(self, event):
        """Add obstacle point."""
        point = Point(event.x, event.y)
        self.obstacle_points.append(point)
        self._update_status(f"Added obstacle at ({event.x}, {event.y}) | Total: {len(self.obstacle_points)}")
        self._redraw()
    
    def _on_right_click(self, event):
        """Set robot path start/end points."""
        if self.path_start is None:
            self.path_start = Point(event.x, event.y)
            self._update_status(f"Path start: ({event.x}, {event.y})")
        elif self.path_end is None:
            self.path_end = Point(event.x, event.y)
            self._update_status(f"Path end: ({event.x}, {event.y})")
        else:
            self.path_start = Point(event.x, event.y)
            self.path_end = None
            self.collision_points = []
            self._update_status(f"Path reset. Start: ({event.x}, {event.y})")
        self._redraw()
    
    def _compute_hulls(self, silent=False):
        """Compute convex hulls using selected clustering method."""
        if len(self.obstacle_points) < 3:
            if not silent:
                self._update_status("Need at least 3 obstacles to compute hulls")
            return
        
        method = self.clustering_method.get()
        self.dbscan_failed = False
        
        if method == "kmeans":
            # K-Means clustering
            k = self.num_clusters
            if k == 1:
                clusters = [self.obstacle_points]
            else:
                clusters = kmeans_cluster(self.obstacle_points, k)
            
            self.noise_points = []
            status_msg = f"K-Means: {len(clusters)} cluster(s)"
        
        else:
            # DBSCAN clustering with KD-tree
            eps = self.eps_var.get()
            min_pts = self.minpts_var.get()
            
            clusters, self.noise_points = dbscan_cluster(
                self.obstacle_points, eps, min_pts
            )
            
            status_msg = f"DBSCAN: {len(clusters)} cluster(s), {len(self.noise_points)} noise points (KD-tree indexed)"
        
        # Compute convex hull for each cluster
        self.convex_hulls = []
        for cluster in clusters:
            if len(cluster) >= 3:
                hull = compute_convex_hull(cluster)
                self.convex_hulls.append(hull)
            elif len(cluster) > 0:
                self.convex_hulls.append(Polygon(cluster))
        
        if not silent:
            self._update_status(status_msg)
        self._redraw()
    
    def _check_collision(self):
        """Check for collision with intelligent fallback."""
        if not self.convex_hulls:
            self._update_status("Compute clusters first!")
            return
        
        if self.path_start is None or self.path_end is None:
            self._update_status("Set complete path first!")
            return
        
        robot_path = LineSegment(self.path_start, self.path_end)
        has_collision, self.collision_points = check_all_hulls_collision(
            robot_path, self.convex_hulls
        )
        
        # DBSCAN fallback logic
        if has_collision and self.clustering_method.get() == "dbscan":
            self._update_status("DBSCAN clusters still collide. Falling back to single hull...")
            self.dbscan_failed = True
            
            # Compute single hull from all points
            all_points = self.obstacle_points
            single_hull = compute_convex_hull(all_points)
            self.convex_hulls = [single_hull]
            self.noise_points = []
            
            # Recheck collision
            has_collision, self.collision_points = check_all_hulls_collision(
                robot_path, self.convex_hulls
            )
            
            if has_collision:
                self._update_status("COLLISION even with single hull - no safe path exists")
            else:
                self._update_status("Fallback successful: Single hull shows safe path")
        
        elif has_collision:
            points_str = ", ".join([f"({p.x:.1f}, {p.y:.1f})" for p in self.collision_points])
            self._update_status(f"COLLISION at {len(self.collision_points)} point(s): {points_str}")
        else:
            method = "K-Means" if self.clustering_method.get() == "kmeans" else "DBSCAN"
            self._update_status(f"No collision! Path is safe with {method} clustering")
        
        self._redraw()
    
    def _clear_all(self):
        """Clear everything."""
        self.obstacle_points = []
        self.convex_hulls = []
        self.path_start = None
        self.path_end = None
        self.collision_points = []
        self.noise_points = []
        self.dbscan_failed = False
        self._update_status("All cleared")
        self._redraw()
    
    def _clear_path(self):
        """Clear only the path."""
        self.path_start = None
        self.path_end = None
        self.collision_points = []
        self._update_status("Path cleared")
        self._redraw()
    
    def _update_status(self, message: str):
        """Update status label."""
        self.status_label.config(text=message)
    
    def _redraw(self):
        """Redraw all elements on canvas."""
        self.canvas.delete("all")
        
        # Draw convex hulls
        for idx, hull in enumerate(self.convex_hulls):
            if len(hull.vertices) > 0:
                if self.dbscan_failed:
                    # Orange for fallback hull
                    self._draw_polygon(hull, self.COLOR_FALLBACK, "#fdebd0")
                else:
                    color_idx = idx % len(self.hull_colors)
                    outline_color, fill_color = self.hull_colors[color_idx]
                    self._draw_polygon(hull, outline_color, fill_color)
        
        # Draw obstacle points
        for point in self.obstacle_points:
            # Check if it's a noise point
            is_noise = any(point.x == np.x and point.y == np.y for np in self.noise_points)
            color = self.COLOR_NOISE if is_noise else self.COLOR_OBSTACLE
            self._draw_point(point, color, 6)
        
        # Draw robot path
        if self.path_start and self.path_end:
            has_collision = len(self.collision_points) > 0
            color = self.COLOR_PATH_COLLISION if has_collision else self.COLOR_PATH_SAFE
            self._draw_line_segment(
                LineSegment(self.path_start, self.path_end), 
                color, 
                width=3
            )
        
        # Draw path endpoints
        if self.path_start:
            self._draw_point(self.path_start, self.COLOR_PATH_SAFE, 8, outline="white")
        if self.path_end:
            self._draw_point(self.path_end, self.COLOR_PATH_SAFE, 8, outline="white")
        
        # Draw collision points
        for point in self.collision_points:
            self._draw_collision_marker(point)
        
        # Draw legend
        if len(self.convex_hulls) > 1 or self.noise_points or self.dbscan_failed:
            self._draw_legend()
    
    def _draw_point(self, point: Point, color: str, size: int, outline: str = ""):
        """Draw a point as a circle."""
        r = size / 2
        self.canvas.create_oval(
            point.x - r, point.y - r,
            point.x + r, point.y + r,
            fill=color,
            outline=outline if outline else color,
            width=2 if outline else 1
        )
    
    def _draw_line_segment(self, segment: LineSegment, color: str, width: int = 2):
        """Draw a line segment."""
        self.canvas.create_line(
            segment.start.x, segment.start.y,
            segment.end.x, segment.end.y,
            fill=color,
            width=width
        )
    
    def _draw_polygon(self, polygon: Polygon, outline_color: str, fill_color: str):
        """Draw a polygon."""
        if len(polygon.vertices) < 2:
            return
        
        coords = []
        for vertex in polygon.vertices:
            coords.extend([vertex.x, vertex.y])
        
        self.canvas.create_polygon(
            coords,
            fill=fill_color,
            outline=outline_color,
            width=2
        )
        
        for vertex in polygon.vertices:
            self._draw_point(vertex, outline_color, 5)
    
    def _draw_collision_marker(self, point: Point):
        """Draw a collision marker (X)."""
        size = 10
        self.canvas.create_line(
            point.x - size, point.y - size,
            point.x + size, point.y + size,
            fill=self.COLOR_COLLISION_POINT,
            width=3
        )
        self.canvas.create_line(
            point.x - size, point.y + size,
            point.x + size, point.y - size,
            fill=self.COLOR_COLLISION_POINT,
            width=3
        )
        self.canvas.create_oval(
            point.x - size - 2, point.y - size - 2,
            point.x + size + 2, point.y + size + 2,
            outline=self.COLOR_COLLISION_POINT,
            width=2
        )
    
    def _draw_legend(self):
        """Draw legend for clusters and special cases."""
        x_start = 10
        y_start = 10
        box_size = 15
        line_height = 25
        y_pos = y_start
        
        # Fallback indicator
        if self.dbscan_failed:
            self.canvas.create_rectangle(
                x_start, y_pos,
                x_start + box_size, y_pos + box_size,
                fill="#fdebd0",
                outline=self.COLOR_FALLBACK,
                width=2
            )
            self.canvas.create_text(
                x_start + box_size + 5, y_pos + box_size/2,
                text="Fallback: Single Hull",
                anchor=tk.W,
                font=("TkDefaultFont", 9, "bold")
            )
            y_pos += line_height
        
        # Clusters
        elif len(self.convex_hulls) > 1:
            for idx in range(len(self.convex_hulls)):
                color_idx = idx % len(self.hull_colors)
                outline_color, fill_color = self.hull_colors[color_idx]
                
                self.canvas.create_rectangle(
                    x_start, y_pos,
                    x_start + box_size, y_pos + box_size,
                    fill=fill_color,
                    outline=outline_color,
                    width=2
                )
                self.canvas.create_text(
                    x_start + box_size + 5, y_pos + box_size/2,
                    text=f"Cluster {idx + 1}",
                    anchor=tk.W,
                    font=("TkDefaultFont", 9)
                )
                y_pos += line_height
        
        # Noise points
        if self.noise_points:
            self.canvas.create_oval(
                x_start + 3, y_pos + 3,
                x_start + box_size - 3, y_pos + box_size - 3,
                fill=self.COLOR_NOISE,
                outline=self.COLOR_NOISE
            )
            self.canvas.create_text(
                x_start + box_size + 5, y_pos + box_size/2,
                text=f"Noise Points ({len(self.noise_points)})",
                anchor=tk.W,
                font=("TkDefaultFont", 9),
                fill="#7f8c8d"
            )


# ============================================================================
# MAIN
# ============================================================================

def main():
    root = tk.Tk()
    app = DBSCANCollisionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
