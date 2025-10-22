import tkinter as tk
from tkinter import ttk
import math, random
from typing import List, Optional, Tuple

# ============================================================================
# CORE DATA STRUCTURES
# ============================================================================

class Point:
    """Represents a point in 2D space."""
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
    
    def distance_to(self, other: 'Point') -> float:
        return math.hypot(self.x - other.x, self.y - other.y)
    
    def __repr__(self) -> str:
        return f"Point({self.x:.2f}, {self.y:.2f})"
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, Point):
            return False
        return abs(self.x - other.x) < 1e-9 and abs(self.y - other.y) < 1e-9
    
    def __hash__(self) -> int:
        return hash((round(self.x, 6), round(self.y, 6)))


class LineSegment:
    """Represents a line segment defined by two endpoints."""
    def __init__(self, start: Point, end: Point):
        self.start = start
        self.end = end
    
    def __repr__(self) -> str:
        return f"LineSegment({self.start}, {self.end})"


class Polygon:
    """Represents a polygon defined by an ordered list of vertices."""
    def __init__(self, vertices: List[Point]):
        self.vertices = vertices
    
    def __repr__(self):
        return f"Polygon({len(self.vertices)} vertices)"


# ============================================================================
# GEOMETRIC PRIMITIVES
# ============================================================================

def cross_product(p1: Point, p2: Point, p3: Point) -> float:
    """
    Computes the 2D cross product for orientation test.
    Returns:
        > 0 for counter-clockwise turn (left turn)
        < 0 for clockwise turn (right turn)
        = 0 for collinear points
    """
    return (p2.x - p1.x) * (p3.y - p1.y) - (p2.y - p1.y) * (p3.x - p1.x)


def calculate_intersection(seg1: LineSegment, seg2: LineSegment) -> Optional[Point]:
    """
    Calculates the intersection point of two line segments using parametric form.
    Returns the intersection point if it exists, None otherwise.
    """
    p1, p2 = seg1.start, seg1.end
    p3, p4 = seg2.start, seg2.end
    
    # Calculate denominator
    denominator = (p1.x - p2.x) * (p3.y - p4.y) - (p1.y - p2.y) * (p3.x - p4.x)
    
    # Check if lines are parallel or collinear
    if abs(denominator) < 1e-9:
        return None
    
    # Calculate parameter t
    t_numerator = (p1.x - p3.x) * (p3.y - p4.y) - (p1.y - p3.y) * (p3.x - p4.x)
    t = t_numerator / denominator
    
    # Calculate parameter u
    u_numerator = -((p1.x - p2.x) * (p1.y - p3.y) - (p1.y - p2.y) * (p1.x - p3.x))
    u = u_numerator / denominator
    
    # Check if intersection lies on both segments
    if 0 <= t <= 1 and 0 <= u <= 1:
        intersection_point = Point(
            p1.x + t * (p2.x - p1.x),
            p1.y + t * (p2.y - p1.y)
        )
        return intersection_point
    
    return None


# ============================================================================
# CONVEX HULL ALGORITHM (Andrew's Monotone Chain)
# ============================================================================

def compute_convex_hull(points: List[Point]) -> Polygon:
    """
    Computes the convex hull using Andrew's Monotone Chain algorithm.
    Time Complexity: O(n log n)
    """
    if len(points) <= 2:
        return Polygon(points)
    
    # Sort points lexicographically (by x, then y)
    sorted_points = sorted(points, key=lambda p: (p.x, p.y))
    
    # Remove duplicates
    unique_points = []
    for p in sorted_points:
        if not unique_points or unique_points[-1] != p:
            unique_points.append(p)
    
    if len(unique_points) <= 2:
        return Polygon(unique_points)
    
    # Build lower hull
    lower = []
    for p in unique_points:
        while len(lower) >= 2 and cross_product(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    
    # Build upper hull
    upper = []
    for p in reversed(unique_points):
        while len(upper) >= 2 and cross_product(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    
    # Remove last point of each half to avoid duplication
    lower.pop()
    upper.pop()
    
    # Concatenate lower and upper hull
    hull_vertices = lower + upper
    
    return Polygon(hull_vertices)



# ============================================================================
# K-MEANS CLUSTERING ALGORITHM
# ============================================================================

def kmeans_cluster(points: List[Point], k: int, max_iterations: int = 50) -> List[List[Point]]:
    """
    Clusters points using K-means algorithm.
    Time Complexity: O(n * k * iterations)
    
    Args:
        points: List of points to cluster
        k: Number of clusters
        max_iterations: Maximum iterations for convergence
    
    Returns:
        List of k clusters, each containing a list of points
    """
    if len(points) <= k:
        return [[p] for p in points]
    
    # Initialize centroids randomly
    centroids = random.sample(points, k)
    
    for iteration in range(max_iterations):
        # Assign points to nearest centroid
        clusters = [[] for _ in range(k)]
        for point in points:
            # Find nearest centroid
            distances = [point.distance_to(c) for c in centroids]
            nearest_idx = distances.index(min(distances))
            clusters[nearest_idx].append(point)
        
        # Remove empty clusters
        clusters = [c for c in clusters if c]
        if len(clusters) < k:
            k = len(clusters)
            centroids = centroids[:k]
        
        # Recalculate centroids
        new_centroids = []
        for cluster in clusters:
            if cluster:
                avg_x = sum(p.x for p in cluster) / len(cluster)
                avg_y = sum(p.y for p in cluster) / len(cluster)
                new_centroids.append(Point(avg_x, avg_y))
        
        # Check for convergence
        converged = all(
            new_centroids[i].distance_to(centroids[i]) < 1e-3
            for i in range(len(new_centroids))
        )
        
        centroids = new_centroids
        
        if converged:
            break
    
    return clusters



# ============================================================================
# COLLISION DETECTION
# ============================================================================

def find_collision_points(robot_path: LineSegment, obstacle_hull: Polygon) -> List[Point]:
    """
    Finds all collision points between the robot's path and the obstacle hull.
    Time Complexity: O(h) where h is the number of hull vertices
    """
    collision_points = []
    num_vertices = len(obstacle_hull.vertices)
    
    if num_vertices < 2:
        return collision_points
    
    # Check intersection with each edge of the hull
    for i in range(num_vertices):
        p1 = obstacle_hull.vertices[i]
        p2 = obstacle_hull.vertices[(i + 1) % num_vertices]
        hull_edge = LineSegment(p1, p2)
        
        intersection_point = calculate_intersection(robot_path, hull_edge)
        
        if intersection_point is not None:
            collision_points.append(intersection_point)
    
    return collision_points


def check_all_hulls_collision(robot_path: LineSegment, hulls: List[Polygon]) -> Tuple[bool, List[Point]]:
    """
    Check collision against all convex hulls.
    Returns (has_collision, all_collision_points)
    """
    all_collisions = []
    for hull in hulls:
        collisions = find_collision_points(robot_path, hull)
        all_collisions.extend(collisions)
    
    return len(all_collisions) > 0, all_collisions



# ============================================================================
# GUI APPLICATION
# ============================================================================

class RobotCollisionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Robot Path Collision Detection System")
        
        # Application state
        self.obstacle_points = []
        self.convex_hull = None
        self.path_start = None
        self.path_end = None
        self.collision_points = []
        
        # Colors
        self.COLOR_OBSTACLE = "#2c3e50"
        self.COLOR_HULL = "#3498db"
        self.COLOR_HULL_FILL = "#ecf0f1"
        self.COLOR_PATH_SAFE = "#27ae60"
        self.COLOR_PATH_COLLISION = "#e74c3c"
        self.COLOR_COLLISION_POINT = "#e74c3c"
        self.COLOR_BG = "#ffffff"
        
        self._setup_ui()
    
    def _setup_ui(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Canvas
        self.canvas = tk.Canvas(
            main_frame, 
            width=800, 
            height=600, 
            bg=self.COLOR_BG,
            highlightthickness=1,
            highlightbackground="#bdc3c7"
        )
        self.canvas.grid(row=0, column=0, columnspan=4, pady=(0, 10))
        
        # Bind mouse events
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Shift-Button-1>", self._on_right_click)
        
        # Control buttons
        ttk.Button(
            main_frame, 
            text="Compute Hull", 
            command=self._compute_hull
        ).grid(row=1, column=0, padx=5, sticky=tk.W+tk.E)
        
        ttk.Button(
            main_frame, 
            text="Check Collision", 
            command=self._check_collision
        ).grid(row=1, column=1, padx=5, sticky=tk.W+tk.E)
        
        ttk.Button(
            main_frame, 
            text="Clear All", 
            command=self._clear_all
        ).grid(row=1, column=2, padx=5, sticky=tk.W+tk.E)
        
        ttk.Button(
            main_frame, 
            text="Clear Path", 
            command=self._clear_path
        ).grid(row=1, column=3, padx=5, sticky=tk.W+tk.E)
        
        # Status label
        self.status_label = ttk.Label(
            main_frame, 
            text="Left-click to add obstacles | Right-click to set path start/end",
            relief=tk.SUNKEN,
            padding=5
        )
        self.status_label.grid(row=2, column=0, columnspan=4, pady=(10, 0), sticky=tk.W+tk.E)
        
        # Info label
        info_text = "Instructions:\n" \
                   "• Left-click: Add obstacle points\n" \
                   "• Right-click: Set robot path (first click = start, second = end)\n" \
                   "• Click 'Compute Hull' to calculate convex hull\n" \
                   "• Click 'Check Collision' to test path"
        info_label = ttk.Label(main_frame, text=info_text, justify=tk.LEFT, foreground="#7f8c8d")
        info_label.grid(row=3, column=0, columnspan=4, pady=(5, 0), sticky=tk.W)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
    
    def _on_left_click(self, event):
        """Add obstacle point."""
        point = Point(event.x, event.y)
        self.obstacle_points.append(point)
        self._update_status(f"Added obstacle point at ({event.x}, {event.y})")
        self._redraw()
    
    def _on_right_click(self, event):
        """Set robot path start/end points."""
        if self.path_start is None:
            self.path_start = Point(event.x, event.y)
            self._update_status(f"Path start set at ({event.x}, {event.y})")
        elif self.path_end is None:
            self.path_end = Point(event.x, event.y)
            self._update_status(f"Path end set at ({event.x}, {event.y})")
        else:
            # Reset path
            self.path_start = Point(event.x, event.y)
            self.path_end = None
            self.collision_points = []
            self._update_status(f"Path reset. Start set at ({event.x}, {event.y})")
        self._redraw()
    
    def _compute_hull(self):
        """Compute convex hull from obstacle points."""
        if len(self.obstacle_points) < 3:
            self._update_status("Need at least 3 obstacle points to compute hull")
            return
        
        self.convex_hull = compute_convex_hull(self.obstacle_points)
        self._update_status(f"Convex hull computed with {len(self.convex_hull.vertices)} vertices")
        self._redraw()
    
    def _check_collision(self):
        """Check for collision between path and hull."""
        if self.convex_hull is None:
            self._update_status("Compute hull first!")
            return
        
        if self.path_start is None or self.path_end is None:
            self._update_status("Set complete path first (start and end points)")
            return
        
        robot_path = LineSegment(self.path_start, self.path_end)
        self.collision_points = find_collision_points(robot_path, self.convex_hull)
        
        if self.collision_points:
            points_str = ", ".join([f"({p.x:.1f}, {p.y:.1f})" for p in self.collision_points])
            self._update_status(f"COLLISION DETECTED at: {points_str}")
        else:
            self._update_status("No collision detected - Path is safe!")
        
        self._redraw()
    
    def _clear_all(self):
        """Clear everything."""
        self.obstacle_points = []
        self.convex_hull = None
        self.path_start = None
        self.path_end = None
        self.collision_points = []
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
        
        # Draw convex hull (if computed)
        if self.convex_hull and len(self.convex_hull.vertices) > 0:
            self._draw_polygon(self.convex_hull)
        
        # Draw obstacle points
        for point in self.obstacle_points:
            self._draw_point(point, self.COLOR_OBSTACLE, 6)
        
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
    
    def _draw_polygon(self, polygon: Polygon):
        """Draw a polygon (convex hull)."""
        if len(polygon.vertices) < 2:
            return
        
        # Create coordinate list for polygon
        coords = []
        for vertex in polygon.vertices:
            coords.extend([vertex.x, vertex.y])
        
        # Draw filled polygon
        self.canvas.create_polygon(
            coords,
            fill=self.COLOR_HULL_FILL,
            outline=self.COLOR_HULL,
            width=2
        )
        
        # Draw vertices
        for vertex in polygon.vertices:
            self._draw_point(vertex, self.COLOR_HULL, 5)
    
    def _draw_collision_marker(self, point: Point):
        """Draw a collision marker (X)."""
        size = 10
        # Draw X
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
        # Draw circle around it
        self.canvas.create_oval(
            point.x - size - 2, point.y - size - 2,
            point.x + size + 2, point.y + size + 2,
            outline=self.COLOR_COLLISION_POINT,
            width=2
        )


# ============================================================================
# MAIN
# ============================================================================

def main():
    root = tk.Tk()
    app = RobotCollisionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()