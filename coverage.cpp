// Optional C++17 implementation of the coverage seed in baselines.py.
// g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared coverage.cpp -o _coverage.so
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace {
using Byte = std::uint8_t;
constexpr int max_anchors = 8;  // two endpoints, at most six insertions
constexpr int pad = 4;
constexpr double inf = std::numeric_limits<double>::infinity();

struct Point {
    double x, y;
    Point operator-(Point p) const { return {x - p.x, y - p.y}; }
    Point unit() const {
        const double d = std::max(std::sqrt(x*x + y*y), 1.e-12);
        return {x/d, y/d};
    }
    double dot(Point p) const { return x*p.x + y*p.y; }
};

Point tangent(Point a, Point b, Point c) {
    return Point{(c.x-b.x) + .25*(b.x-a.x), (c.y-b.y) + .25*(b.y-a.y)}.unit();
}

// Only distances below 3.5 change the penalty. For the OpenCV L2 5x5
// chamfer mask these seven shells exhaust such distances.
float clearance(const Byte* p, int w) {
    if (!p[-1] || !p[1] || !p[-w] || !p[w]) return 1.f;
    if (!p[-w-1] || !p[-w+1] || !p[w-1] || !p[w+1]) return 1.4f;
    if (!p[-2] || !p[2] || !p[-2*w] || !p[2*w]) return 2.f;
    if (!p[-w-2] || !p[-w+2] || !p[w-2] || !p[w+2] ||
        !p[-2*w-1] || !p[-2*w+1] || !p[2*w-1] || !p[2*w+1]) return 2.1969f;
    if (!p[-2*w-2] || !p[-2*w+2] || !p[2*w-2] || !p[2*w+2]) return 2.8f;
    if (!p[-3] || !p[3] || !p[-3*w] || !p[3*w]) return 3.f;
    if (!p[-w-3] || !p[-w+3] || !p[w-3] || !p[w+3] ||
        !p[-3*w-1] || !p[-3*w+1] || !p[3*w-1] || !p[3*w+1]) return 3.1969f;
    return 3.5f;
}

int reflect101(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2*n - i - 2;
    return i;
}

// Evaluate the 5x5 box blur only at vertices.
float old_ink(const Byte* old, int w, int h, int x, int y) {
    int sum = 0;
    if (x >= 2 && x+2 < w && y >= 2 && y+2 < h) {
        for (int k = y-2; k <= y+2; ++k) {
            const auto* row = old + k*w + x - 2;
            for (int j = 0; j < 5; ++j) sum += row[j] != 0;
        }
    } else {
        for (int k = y-2; k <= y+2; ++k) {
            const auto* row = old + reflect101(k, h)*w;
            for (int j = x-2; j <= x+2; ++j) sum += row[reflect101(j,w)] != 0;
        }
    }
    return float(sum)/25.f;
}

struct Vertex {
    int pixel, x, y;
    float weight, penalty;
    Point xy() const { return {double(x), double(y)}; }
};
struct Tree {
    std::vector<double> distance;
    std::vector<int> parent;
};
using Route = std::array<int, max_anchors>;

struct Graph {
    int stride, size, lo_x, lo_y, hi_x = 0, hi_y = 0;
    std::array<int, 8> offsets;
    std::vector<int> ids, candidates;
    std::vector<Vertex> vertices;
    std::vector<Byte> scratch;
    std::vector<float> field;
    std::array<Tree, max_anchors> tree;
    Route root{}, route{};
    std::vector<int> path, chain;
    double costs[max_anchors][max_anchors]{};
    Point start, end, incoming, outgoing;

    Graph(const Byte* old, const Byte* ink, int w, int h,
          const Point* left, const Point* right)
        : stride(w + 2*pad), size(stride*(h + 2*pad)), lo_x(w), lo_y(h),
          offsets{-stride-1, -stride, -stride+1, -1, 1, stride-1, stride, stride+1},
          ids(size, -1), scratch(size, 0), start(left[2]), end(right[0]),
          incoming(tangent(left[0], left[1], left[2])),
          outgoing(tangent(right[2], right[1], right[0])) {
        outgoing.x = -outgoing.x;
        outgoing.y = -outgoing.y;
        const int reserve = std::min(w*h, 1024);
        vertices.reserve(reserve);
        candidates.reserve(reserve);
        for (int y = 0; y < h; ++y)
            std::memcpy(scratch.data() + (y+pad)*stride + pad, ink+y*w, w);

        double first_dist = inf, last_dist = inf;
        for (int y = 0; y < h; ++y) {
            const int offset = (y+pad)*stride + pad;
            for (int x = 0; x < w; ++x) {
                int pixel = offset+x;
                if (!scratch[pixel]) continue;
                const int id = int(vertices.size());
                ids[pixel] = id;
                const float penalty = 3.5f - clearance(scratch.data()+pixel, stride);
                const float weight = 1.f + .4f*(penalty*penalty)
                                         + .65f*old_ink(old,w,h,x,y);
                vertices.push_back({pixel,x,y,weight,penalty});
                if (!old[y*w+x]) candidates.push_back(id);
                lo_x = std::min(lo_x,x); hi_x = std::max(hi_x,x);
                lo_y = std::min(lo_y,y); hi_y = std::max(hi_y,y);
                const auto a = vertices.back().xy() - start;
                const auto b = vertices.back().xy() - end;
                const double da = a.dot(a), db = b.dot(b);
                if (da < first_dist) { first_dist = da; root[0] = id; }
                if (db < last_dist) { last_dist = db; root[1] = id; }
            }
        }
    }

    // CSR neighbor order is increasing row-major pixel id. Equal-length
    // paths retain their first predecessor, like scipy.sparse.csgraph.
    void expand(int a) {
        auto& t = tree[a];
        t.distance.assign(vertices.size(),inf);
        t.parent.resize(vertices.size());
        using Item = std::pair<double,int>;
        std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
        t.distance[root[a]] = 0.;
        heap.emplace(0.,root[a]);
        const double step[8] = {std::sqrt(2.),1.,std::sqrt(2.),1.,
                                1.,std::sqrt(2.),1.,std::sqrt(2.)};
        while (!heap.empty()) {
            const auto [d, i] = heap.top();
            heap.pop();
            if (d > t.distance[i]) continue;
            const Vertex& v = vertices[i];
            const int* indices = ids.data() + v.pixel;
            for (int k = 0; k < 8; ++k) {
                const int j = indices[offsets[k]];
                if (j < 0) continue;
                // NumPy adds the two float32 weights before scaling in float64.
                double value = d + step[k]*(v.weight + vertices[j].weight)/2.;
                if (value < t.distance[j]) {
                    t.distance[j] = value;
                    t.parent[j] = i;
                    heap.emplace(value,j);
                }
            }
        }
    }

    void reverse_leg(int a, int b) {
        chain.clear();
        for (int j = root[b]; j != root[a]; j = tree[a].parent[j])
            chain.push_back(j);
        chain.push_back(root[a]);
    }

    double cost(int a, int b) {
        if (costs[a][b] > 0.) return costs[a][b];
        double value = tree[a].distance[root[b]];
        if (a == 0 || b == 1) {
            reverse_leg(a,b);
            int n = int(chain.size()) - 1;
            int k = std::min(5,n);
            if (a == 0) {
                auto v = vertices[chain[n-k]].xy() - vertices[chain[n]].xy();
                value += 5.*(1. - incoming.dot(v.unit()));
            }
            if (b == 1) {
                auto v = vertices[chain[0]].xy() - vertices[chain[k]].xy();
                value += 5.*(1. - outgoing.dot(v.unit()));
            }
        }
        return costs[a][b] = value;
    }

    void insert(int a) {
        // Insert at each interior position, then consider all reversed
        // interiors. A strict comparison preserves the baseline's tie rule.
        double best = inf;
        Route chosen{};
        for (int rev = 0; rev <= 1; ++rev) {
            for (int i = 1; i < a; ++i) {
                Route proposal = route;
                for (int j = a; j > i; --j) proposal[j] = proposal[j-1];
                proposal[i] = a;
                if (rev) std::reverse(proposal.begin()+1,proposal.begin()+a);
                double value = 0.;
                for (int j = 0; j < a; ++j) value += cost(proposal[j],proposal[j+1]);
                if (value < best) { best = value; chosen = proposal; }
            }
        }
        route = chosen;
    }

    void route_points(int count) {
        path.clear();
        path.push_back(root[0]);
        for (int i = 1; i < count; ++i) {
            reverse_leg(route[i-1],route[i]);
            path.insert(path.end(), chain.rbegin()+1, chain.rend());
        }
    }

    bool uncovered() {
        // Exact radius-4.5 neighborhood under the L2 5x5 chamfer mask.
        // Skip a full distance transform when no new ink lies outside it.
        std::fill(scratch.begin(), scratch.end(), Byte{0});
        for (int id : path) {
            Byte* c = scratch.data() + vertices[id].pixel;
            for (int dy = -2; dy <= 2; ++dy) std::memset(c+dy*stride-4,1,9);
            std::memset(c-3*stride-3,1,7);
            std::memset(c+3*stride-3,1,7);
            std::memset(c-4*stride-2,1,5);
            std::memset(c+4*stride-2,1,5);
        }
        for (int i : candidates) if (!scratch[vertices[i].pixel]) return true;
        return false;
    }

    // Two causal passes with straight, diagonal and knight moves. All
    // relevant sites are inside the bounding box of the final ink.
    static float chamfer(const float* p, int sx, int sy) {
        const float axial = std::min(p[sx], p[sy]) + 1.f;
        const float diagonal = std::min(p[sy-1], p[sy+1]) + 1.4f;
        const float knight = std::min(std::min(p[sy-2],p[sy+2]),
                                      std::min(p[2*sy-1],p[2*sy+1])) + 2.1969f;
        return std::min(std::min(*p,axial),std::min(diagonal,knight));
    }

    int farthest() {
        field.assign(size,1.e20f);
        for (int i : path) field[vertices[i].pixel] = 0.f;
        for (int y = lo_y; y <= hi_y; ++y) {
            float* row = field.data() + (y+pad)*stride + pad;
            for (int x = lo_x; x <= hi_x; ++x)
                row[x] = chamfer(row+x,-1,-stride);
        }
        for (int y = hi_y; y >= lo_y; --y) {
            float* row = field.data() + (y+pad)*stride + pad;
            for (int x = hi_x; x >= lo_x; --x)
                row[x] = chamfer(row+x,1,stride);
        }
        float best = 2.5f;
        int chosen = -1;
        for (int id : candidates) {
            const Vertex& v = vertices[id];
            const float score = field[v.pixel] - 1.6f*v.penalty;
            if (score > best) { chosen = id; best = score; }
        }
        return chosen;
    }

    int run(double* output, int capacity) {
        if (vertices.empty()) return 0;
        expand(0);
        auto connected = [&](int i) { return std::isfinite(tree[0].distance[i]); };
        if (!connected(root[1])) return 0;
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                        [&](int i) { return !connected(i); }),
                         candidates.end());
        route[1] = 1;
        route_points(2);
        for (int a = 2; a < max_anchors && uncovered(); ++a) {
            root[a] = farthest();
            if (root[a] < 0) break;
            expand(a);
            insert(a);
            route_points(a+1);
        }
        int n = std::max(2,int(path.size()));
        if (n > capacity) return n;
        output[0] = start.x; output[1] = start.y;
        Point prev = start;
        for (int i = 1; i < n-1; ++i) {
            Point p = vertices[path[i]].xy();
            Point next = i+1 == n-1 ? end : vertices[path[i+1]].xy();
            output[2*i] = .25*(prev.x + 2.*p.x + next.x);
            output[2*i+1] = .25*(prev.y + 2.*p.y + next.y);
            prev = p;
        }
        output[2*n-2] = end.x; output[2*n-1] = end.y;
        return n;
    }
};
}  // namespace

// Positive return = required number of output rows. If above capacity,
// the caller must retry with a larger buffer. Zero means no connected path.
extern "C" int coverage_seed(const Byte* before, const Byte* after, int w, int h,
                             const double* left, const double* right,
                             double* output, int capacity) noexcept {
    constexpr auto limit = std::numeric_limits<int>::max();
    const auto padded = (std::int64_t(w)+2*pad)*(std::int64_t(h)+2*pad);
    if (!before || !after || !left || !right || !output || w <= 0 || h <= 0 ||
        padded > limit/(max_anchors*2) || capacity < 0) return -1;
    try {
        Point l[3], r[3];
        static_assert(sizeof(Point) == 2*sizeof(double));
        std::memcpy(l,left,sizeof(l));
        std::memcpy(r,right,sizeof(r));
        for (int i = 0; i < 3; ++i)
            if (!std::isfinite(l[i].x) || !std::isfinite(l[i].y) ||
                !std::isfinite(r[i].x) || !std::isfinite(r[i].y)) return -1;
        Graph g(before, after, w, h, l, r);
        return g.run(output,capacity);
    } catch (...) {
        return -2;
    }
}
