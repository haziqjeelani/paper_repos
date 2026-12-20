#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

// The output is the number of ordered vertex pairs disconnected by removing
// each open edge, on one percolation realization per row.
extern "C" void bridge_effects(int n, int m, const int* endpoints, int rows,
                               const uint8_t* masks, uint16_t* values) {
    std::vector<std::vector<std::pair<int, int>>> adjacency(n);
    for (int e = 0; e < m; ++e) {
        const int u = endpoints[2 * e], v = endpoints[2 * e + 1];
        adjacency[u].emplace_back(v, e);
        adjacency[v].emplace_back(u, e);
    }
    std::vector<int> visited(n), low(n);
    std::vector<std::pair<int, int>> bridges;
    bridges.reserve(n);
    for (int row = 0; row < rows; ++row) {
        const auto* open = masks + row * m;
        auto* effects = values + row * m;
        std::fill(visited.begin(), visited.end(), -1);
        int time = 0;
        auto traverse = [&](auto&& dfs, int u, int parent_edge) -> int {
            visited[u] = low[u] = time++;
            int size = 1;
            for (const auto& [v, e] : adjacency[u]) {
                if (!open[e] || e == parent_edge) continue;
                if (visited[v] < 0) {
                    const int child_size = dfs(dfs, v, e);
                    size += child_size;
                    low[u] = std::min(low[u], low[v]);
                    if (low[v] > visited[u]) bridges.emplace_back(e, child_size);
                } else {
                    low[u] = std::min(low[u], visited[v]);
                }
            }
            return size;
        };
        for (int u = 0; u < n; ++u) {
            if (visited[u] >= 0) continue;
            bridges.clear();
            const int component_size = traverse(traverse, u, -1);
            for (const auto& [e, child_size] : bridges) {
                effects[e] = 2 * child_size * (component_size - child_size);
            }
        }
    }
}
