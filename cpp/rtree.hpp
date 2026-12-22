#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct MBR {
    std::vector<float> min_b;
    std::vector<float> max_b;

    MBR() = default;

    explicit MBR(int dim)
        : min_b(dim, std::numeric_limits<float>::infinity()),
          max_b(dim, -std::numeric_limits<float>::infinity()) {}

    static MBR from_point(const float* pt, int dim) {
        MBR m;
        m.min_b.assign(pt, pt + dim);
        m.max_b.assign(pt, pt + dim);
        return m;
    }

    void expand(const MBR& other) {
        const size_t d = min_b.size();
        for (size_t i = 0; i < d; ++i) {
            if (other.min_b[i] < min_b[i]) min_b[i] = other.min_b[i];
            if (other.max_b[i] > max_b[i]) max_b[i] = other.max_b[i];
        }
    }

    float margin() const {
        float sum = 0.0f;
        const size_t d = min_b.size();
        for (size_t i = 0; i < d; ++i) {
            sum += (max_b[i] - min_b[i]);
        }
        return sum;
    }

    float enlargement_margin(const MBR& other) const {
        float enlarged = 0.0f;
        float current = 0.0f;
        const size_t d = min_b.size();
        for (size_t i = 0; i < d; ++i) {
            float lo = std::min(min_b[i], other.min_b[i]);
            float hi = std::max(max_b[i], other.max_b[i]);
            enlarged += (hi - lo);
            current += (max_b[i] - min_b[i]);
        }
        return enlarged - current;
    }

    static float merged_margin(const MBR& a, const MBR& b) {
        float sum = 0.0f;
        const size_t d = a.min_b.size();
        for (size_t i = 0; i < d; ++i) {
            float lo = std::min(a.min_b[i], b.min_b[i]);
            float hi = std::max(a.max_b[i], b.max_b[i]);
            sum += (hi - lo);
        }
        return sum;
    }

    float min_dist_sq(const float* q) const {
        float d2 = 0.0f;
        const size_t d = min_b.size();
        for (size_t i = 0; i < d; ++i) {
            if (q[i] < min_b[i]) {
                float diff = min_b[i] - q[i];
                d2 += diff * diff;
            } else if (q[i] > max_b[i]) {
                float diff = q[i] - max_b[i];
                d2 += diff * diff;
            }
        }
        return d2;
    }
};

struct LeafEntry {
    int item_id;
    std::vector<float> point;
};

struct Node {
    bool is_leaf = true;
    MBR mbr;
    std::vector<int> children;       // Used when is_leaf == false
    std::vector<LeafEntry> entries;  // Used when is_leaf == true
};

struct SearchStats {
    int nodes_visited = 0;
    int total_nodes = 0;
    int dist_computations = 0;

    float pruning_ratio() const {
        if (total_nodes == 0) return 0.0f;
        return 1.0f - static_cast<float>(nodes_visited) / static_cast<float>(total_nodes);
    }
};

class RTree {
public:
    RTree(int dim, int max_entries = 16)
        : dim_(dim),
          max_entries_(std::max(4, max_entries)),
          min_entries_(std::max(2, max_entries_ / 2)),
          root_id_(0),
          num_items_(0) {
        if (dim_ <= 0) throw std::invalid_argument("dim must be > 0");
        Node root;
        root.is_leaf = true;
        root.mbr = MBR(dim_);
        nodes_.push_back(std::move(root));
    }

    void insert(int item_id, const float* point) {
        LeafEntry entry{item_id, std::vector<float>(point, point + dim_)};
        MBR entry_mbr = MBR::from_point(point, dim_);

        int split_child = insert_recursive(root_id_, entry, entry_mbr);
        if (split_child != -1) {
            // Root split: create a new root above old root and split_child
            int old_root = root_id_;
            Node new_root;
            new_root.is_leaf = false;
            new_root.children = {old_root, split_child};
            new_root.mbr = MBR(dim_);
            new_root.mbr.expand(nodes_[old_root].mbr);
            new_root.mbr.expand(nodes_[split_child].mbr);

            root_id_ = static_cast<int>(nodes_.size());
            nodes_.push_back(std::move(new_root));
        }
        ++num_items_;
    }

    std::pair<std::vector<std::pair<int, float>>, SearchStats>
    knn(const float* query, int k) const {
        SearchStats stats;
        stats.total_nodes = static_cast<int>(nodes_.size());
        std::vector<std::pair<int, float>> results;
        if (k <= 0 || num_items_ == 0) return {results, stats};

        struct HeapItem {
            float dist_sq;
            bool is_item;
            int id;  // node_id if !is_item, item_id if is_item
            bool operator>(const HeapItem& o) const { return dist_sq > o.dist_sq; }
        };

        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        pq.push({nodes_[root_id_].mbr.min_dist_sq(query), false, root_id_});

        while (!pq.empty() && static_cast<int>(results.size()) < k) {
            HeapItem top = pq.top();
            pq.pop();

            if (top.is_item) {
                results.emplace_back(top.id, std::sqrt(top.dist_sq));
                continue;
            }

            const Node& node = nodes_[top.id];
            ++stats.nodes_visited;

            if (node.is_leaf) {
                for (const auto& e : node.entries) {
                    float d2 = l2_dist_sq(e.point.data(), query);
                    ++stats.dist_computations;
                    pq.push({d2, true, e.item_id});
                }
            } else {
                for (int child_id : node.children) {
                    float d2 = nodes_[child_id].mbr.min_dist_sq(query);
                    pq.push({d2, false, child_id});
                }
            }
        }
        return {results, stats};
    }

    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot open file for writing: " + path);

        auto write_i32 = [&](int32_t v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };

        write_i32(dim_);
        write_i32(max_entries_);
        write_i32(min_entries_);
        write_i32(root_id_);
        write_i32(num_items_);
        write_i32(static_cast<int32_t>(nodes_.size()));

        for (const auto& node : nodes_) {
            uint8_t leaf_flag = node.is_leaf ? 1 : 0;
            out.write(reinterpret_cast<const char*>(&leaf_flag), sizeof(leaf_flag));
            out.write(reinterpret_cast<const char*>(node.mbr.min_b.data()), dim_ * sizeof(float));
            out.write(reinterpret_cast<const char*>(node.mbr.max_b.data()), dim_ * sizeof(float));

            if (node.is_leaf) {
                write_i32(static_cast<int32_t>(node.entries.size()));
                for (const auto& e : node.entries) {
                    write_i32(e.item_id);
                    out.write(reinterpret_cast<const char*>(e.point.data()), dim_ * sizeof(float));
                }
            } else {
                write_i32(static_cast<int32_t>(node.children.size()));
                out.write(reinterpret_cast<const char*>(node.children.data()),
                          node.children.size() * sizeof(int));
            }
        }
    }

    static RTree load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open file for reading: " + path);

        auto read_i32 = [&]() {
            int32_t v = 0;
            in.read(reinterpret_cast<char*>(&v), sizeof(v));
            return v;
        };

        int dim = read_i32();
        int max_entries = read_i32();
        int min_entries = read_i32();
        int root_id = read_i32();
        int num_items = read_i32();
        int num_nodes = read_i32();

        RTree tree(dim, max_entries);
        tree.min_entries_ = min_entries;
        tree.root_id_ = root_id;
        tree.num_items_ = num_items;
        tree.nodes_.resize(num_nodes);

        for (int i = 0; i < num_nodes; ++i) {
            Node& node = tree.nodes_[i];
            uint8_t leaf_flag = 0;
            in.read(reinterpret_cast<char*>(&leaf_flag), sizeof(leaf_flag));
            node.is_leaf = (leaf_flag == 1);

            node.mbr = MBR(dim);
            in.read(reinterpret_cast<char*>(node.mbr.min_b.data()), dim * sizeof(float));
            in.read(reinterpret_cast<char*>(node.mbr.max_b.data()), dim * sizeof(float));

            int count = read_i32();
            if (node.is_leaf) {
                node.entries.resize(count);
                for (int j = 0; j < count; ++j) {
                    node.entries[j].item_id = read_i32();
                    node.entries[j].point.resize(dim);
                    in.read(reinterpret_cast<char*>(node.entries[j].point.data()), dim * sizeof(float));
                }
            } else {
                node.children.resize(count);
                in.read(reinterpret_cast<char*>(node.children.data()), count * sizeof(int));
            }
        }
        return tree;
    }

    int dim() const { return dim_; }
    int size() const { return num_items_; }
    int num_nodes() const { return static_cast<int>(nodes_.size()); }

private:
    int dim_;
    int max_entries_;
    int min_entries_;
    int root_id_;
    int num_items_;
    std::vector<Node> nodes_;

    float l2_dist_sq(const float* a, const float* b) const {
        float d2 = 0.0f;
        for (int i = 0; i < dim_; ++i) {
            float diff = a[i] - b[i];
            d2 += diff * diff;
        }
        return d2;
    }

    void recompute_mbr(int node_id) {
        Node& node = nodes_[node_id];
        node.mbr = MBR(dim_);
        if (node.is_leaf) {
            for (const auto& e : node.entries) {
                node.mbr.expand(MBR::from_point(e.point.data(), dim_));
            }
        } else {
            for (int cid : node.children) {
                node.mbr.expand(nodes_[cid].mbr);
            }
        }
    }

    int choose_subtree(int node_id, const MBR& target) const {
        const Node& node = nodes_[node_id];
        int best_child = node.children[0];
        float best_enlarge = std::numeric_limits<float>::infinity();
        float best_margin = std::numeric_limits<float>::infinity();

        for (int cid : node.children) {
            const MBR& cmbr = nodes_[cid].mbr;
            float enlarge = cmbr.enlargement_margin(target);
            float m = cmbr.margin();
            if (enlarge < best_enlarge || (enlarge == best_enlarge && m < best_margin)) {
                best_enlarge = enlarge;
                best_margin = m;
                best_child = cid;
            }
        }
        return best_child;
    }

    // Returns -1 if no split, or the new sibling node_id if node_id split
    int insert_recursive(int node_id, const LeafEntry& entry, const MBR& entry_mbr) {
        if (nodes_[node_id].is_leaf) {
            nodes_[node_id].entries.push_back(entry);
            nodes_[node_id].mbr.expand(entry_mbr);
            if (static_cast<int>(nodes_[node_id].entries.size()) > max_entries_) {
                return split_leaf(node_id);
            }
            return -1;
        }

        int child_id = choose_subtree(node_id, entry_mbr);
        int new_child = insert_recursive(child_id, entry, entry_mbr);

        if (new_child == -1) {
            nodes_[node_id].mbr.expand(nodes_[child_id].mbr);
            return -1;
        }

        nodes_[node_id].children.push_back(new_child);
        nodes_[node_id].mbr.expand(nodes_[child_id].mbr);
        nodes_[node_id].mbr.expand(nodes_[new_child].mbr);

        if (static_cast<int>(nodes_[node_id].children.size()) > max_entries_) {
            return split_internal(node_id);
        }
        return -1;
    }

    // Quadratic split helper over arbitrary MBR list -> returns indices for group A & group B
    std::pair<std::vector<int>, std::vector<int>>
    quadratic_partition(const std::vector<MBR>& mbrs) const {
        const int n = static_cast<int>(mbrs.size());
        int seed1 = 0, seed2 = 1;
        float worst_waste = -std::numeric_limits<float>::infinity();

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                float waste = MBR::merged_margin(mbrs[i], mbrs[j])
                              - mbrs[i].margin() - mbrs[j].margin();
                if (waste > worst_waste) {
                    worst_waste = waste;
                    seed1 = i;
                    seed2 = j;
                }
            }
        }

        std::vector<int> group_a = {seed1};
        std::vector<int> group_b = {seed2};
        MBR mbr_a = mbrs[seed1];
        MBR mbr_b = mbrs[seed2];

        std::vector<bool> assigned(n, false);
        assigned[seed1] = true;
        assigned[seed2] = true;
        int remaining = n - 2;

        while (remaining > 0) {
            if (static_cast<int>(group_a.size()) + remaining == min_entries_) {
                for (int i = 0; i < n; ++i) {
                    if (!assigned[i]) {
                        group_a.push_back(i);
                        assigned[i] = true;
                    }
                }
                break;
            }
            if (static_cast<int>(group_b.size()) + remaining == min_entries_) {
                for (int i = 0; i < n; ++i) {
                    if (!assigned[i]) {
                        group_b.push_back(i);
                        assigned[i] = true;
                    }
                }
                break;
            }

            int best_idx = -1;
            float max_diff = -1.0f;
            float best_da = 0.0f, best_db = 0.0f;

            for (int i = 0; i < n; ++i) {
                if (assigned[i]) continue;
                float da = mbr_a.enlargement_margin(mbrs[i]);
                float db = mbr_b.enlargement_margin(mbrs[i]);
                float diff = std::fabs(da - db);
                if (diff > max_diff) {
                    max_diff = diff;
                    best_idx = i;
                    best_da = da;
                    best_db = db;
                }
            }

            bool to_a = false;
            if (best_da < best_db) {
                to_a = true;
            } else if (best_db < best_da) {
                to_a = false;
            } else if (mbr_a.margin() != mbr_b.margin()) {
                to_a = mbr_a.margin() < mbr_b.margin();
            } else {
                to_a = group_a.size() <= group_b.size();
            }

            if (to_a) {
                group_a.push_back(best_idx);
                mbr_a.expand(mbrs[best_idx]);
            } else {
                group_b.push_back(best_idx);
                mbr_b.expand(mbrs[best_idx]);
            }
            assigned[best_idx] = true;
            --remaining;
        }
        return {group_a, group_b};
    }

    int split_leaf(int node_id) {
        std::vector<LeafEntry> all = std::move(nodes_[node_id].entries);
        std::vector<MBR> mbrs;
        mbrs.reserve(all.size());
        for (const auto& e : all) {
            mbrs.push_back(MBR::from_point(e.point.data(), dim_));
        }

        auto [ga, gb] = quadratic_partition(mbrs);

        Node sibling;
        sibling.is_leaf = true;
        sibling.mbr = MBR(dim_);
        sibling.entries.reserve(gb.size());
        for (int idx : gb) sibling.entries.push_back(std::move(all[idx]));

        nodes_[node_id].entries.clear();
        nodes_[node_id].entries.reserve(ga.size());
        for (int idx : ga) nodes_[node_id].entries.push_back(std::move(all[idx]));

        int sibling_id = static_cast<int>(nodes_.size());
        nodes_.push_back(std::move(sibling));

        recompute_mbr(node_id);
        recompute_mbr(sibling_id);
        return sibling_id;
    }

    int split_internal(int node_id) {
        std::vector<int> all = std::move(nodes_[node_id].children);
        std::vector<MBR> mbrs;
        mbrs.reserve(all.size());
        for (int cid : all) mbrs.push_back(nodes_[cid].mbr);

        auto [ga, gb] = quadratic_partition(mbrs);

        Node sibling;
        sibling.is_leaf = false;
        sibling.mbr = MBR(dim_);
        sibling.children.reserve(gb.size());
        for (int idx : gb) sibling.children.push_back(all[idx]);

        nodes_[node_id].children.clear();
        nodes_[node_id].children.reserve(ga.size());
        for (int idx : ga) nodes_[node_id].children.push_back(all[idx]);

        int sibling_id = static_cast<int>(nodes_.size());
        nodes_.push_back(std::move(sibling));

        recompute_mbr(node_id);
        recompute_mbr(sibling_id);
        return sibling_id;
    }
};