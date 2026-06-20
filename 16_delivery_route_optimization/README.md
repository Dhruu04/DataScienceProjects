# Project 16: Delivery Route & Fleet Optimizer (VRP)

A logistics decision intelligence system designed for fleet operations and dispatchers. It solves the **Capacitated Vehicle Routing Problem (VRP)** using a custom **Cluster-First, Route-Second** heuristic. It partitions stops using K-Means and optimizes individual vehicle tours using a 2-opt local search Traveling Salesman (TSP) algorithm to reduce daily fuel costs.

---

## Target Audience
* **Logistics & Distribution Managers**: To automate vehicle scheduling and reduce daily fleet mileage.
* **Fleet Dispatchers**: To provide drivers with sequenced, capacity-compliant routing instructions.
* **Sustainability Officers**: To measure carbon emissions reduction resulting from route optimizations.

---

## Technical & Algorithmic Approach

### 1. The VRP Heuristic (Cluster-First, Route-Second)
* **Cluster-First**: delivery stops are grouped geographically into $K$ partitions (matching fleet size) using **K-Means Clustering** based on coordinate offsets, subject to vehicle capacity constraints.
* **Route-Second**: For each vehicle's cluster, we solve the Traveling Salesman Problem (TSP) to sequence visits efficiently.

### 2. The 2-Opt Local Search Algorithm
* Finds a sequence of stops that minimizes path distance. 
* Starts with a nearest-neighbor greedy path, then iteratively swaps pairs of edges to check if the new path has a shorter total distance.
* For any path segments $i$ and $j$, if reversing the segment $[i:j]$ reduces total distance, we apply the swap:
 $$\text{Distance}(\text{Tour}_{\text{new}}) < \text{Distance}(\text{Tour}_{\text{old}}) \implies \text{Swap applied}$$
 This removes path intersections (crossings) from the route map.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [fleet_routes.png](file:///d:/Projects/DataScience/16_delivery_route_optimization/outputs/fleet_routes.png): 2D coordinate plot mapping the depot and showing each vehicle's color-coded optimized route path.
* [distance_comparison.png](file:///d:/Projects/DataScience/16_delivery_route_optimization/outputs/distance_comparison.png): Bar chart comparing the sequential baseline route length vs. the optimized partitioned fleet path.
* [fleet_operations_report.txt](file:///d:/Projects/DataScience/16_delivery_route_optimization/outputs/fleet_operations_report.txt): The formal dispatch manifest outlining mileage reductions, cost savings, and sequenced route instructions.

---

## How to Run
Run the python script to build the stops database, calculate optimized fleet routes, and export the charts:

```bash
python main.py
```
