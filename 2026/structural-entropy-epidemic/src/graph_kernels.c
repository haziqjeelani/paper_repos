#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* Exact unweighted Brandes edge betweenness centrality (CSR graph, undirected). */
void brandes_edge_betweenness(
    int n,
    int m,
    const int *offsets,
    const int *nbrs,
    const int *edge_ids,
    const uint8_t *active,
    double *cb_out
) {
    memset(cb_out, 0, sizeof(double) * m);
    int *dist = (int *)malloc(sizeof(int) * n);
    double *sigma = (double *)malloc(sizeof(double) * n);
    double *delta = (double *)malloc(sizeof(double) * n);
    int *queue = (int *)malloc(sizeof(int) * n);
    int *stack = (int *)malloc(sizeof(int) * n);

    for (int s = 0; s < n; ++s) {
        for (int i = 0; i < n; ++i) {
            dist[i] = -1;
            sigma[i] = 0.0;
            delta[i] = 0.0;
        }
        dist[s] = 0;
        sigma[s] = 1.0;
        int qh = 0, qt = 0, sp = 0;
        queue[qt++] = s;

        while (qh < qt) {
            int v = queue[qh++];
            stack[sp++] = v;
            int dv = dist[v];
            for (int k = offsets[v]; k < offsets[v + 1]; ++k) {
                int eid = edge_ids[k];
                if (!active[eid]) continue;
                int w = nbrs[k];
                if (dist[w] < 0) {
                    dist[w] = dv + 1;
                    queue[qt++] = w;
                }
                if (dist[w] == dv + 1) {
                    sigma[w] += sigma[v];
                }
            }
        }

        while (sp > 0) {
            int w = stack[--sp];
            double coeff = (1.0 + delta[w]) / sigma[w];
            int dw = dist[w];
            for (int k = offsets[w]; k < offsets[w + 1]; ++k) {
                int eid = edge_ids[k];
                if (!active[eid]) continue;
                int v = nbrs[k];
                if (dist[v] == dw - 1) {
                    double c = sigma[v] * coeff;
                    cb_out[eid] += c;
                    delta[v] += c;
                }
            }
        }
    }

    /* Undirected normalization: divide by 2 */
    for (int e = 0; e < m; ++e) {
        cb_out[e] *= 0.5;
    }

    free(dist);
    free(sigma);
    free(delta);
    free(queue);
    free(stack);
}

/* Exact iterative Tarjan bridge finder + connectivity check on active edges. */
int find_bridges(
    int n,
    int m,
    const int *offsets,
    const int *nbrs,
    const int *edge_ids,
    const uint8_t *active,
    uint8_t *is_bridge
) {
    memset(is_bridge, 0, sizeof(uint8_t) * m);
    int *disc = (int *)malloc(sizeof(int) * n);
    int *low = (int *)malloc(sizeof(int) * n);
    int *parent = (int *)malloc(sizeof(int) * n);
    int *peid = (int *)malloc(sizeof(int) * n);
    int *iter = (int *)malloc(sizeof(int) * n);
    int *stk = (int *)malloc(sizeof(int) * n);

    for (int i = 0; i < n; ++i) {
        disc[i] = -1;
        low[i] = 0;
        parent[i] = -1;
        peid[i] = -1;
        iter[i] = offsets[i];
    }

    int timer = 0, visited = 0;
    int top = 0;
    stk[top++] = 0;
    disc[0] = low[0] = timer++;
    visited = 1;

    while (top > 0) {
        int u = stk[top - 1];
        if (iter[u] < offsets[u + 1]) {
            int k = iter[u]++;
            int eid = edge_ids[k];
            if (!active[eid]) continue;
            int v = nbrs[k];
            if (disc[v] == -1) {
                parent[v] = u;
                peid[v] = eid;
                disc[v] = low[v] = timer++;
                visited++;
                stk[top++] = v;
            } else if (eid != peid[u]) {
                if (disc[v] < low[u]) low[u] = disc[v];
            }
        } else {
            top--;
            int p = parent[u];
            if (p != -1) {
                if (low[u] < low[p]) low[p] = low[u];
                if (low[u] > disc[p]) is_bridge[peid[u]] = 1;
            }
        }
    }

    free(disc); free(low); free(parent); free(peid); free(iter); free(stk);
    return (visited == n) ? 1 : 0;
}
