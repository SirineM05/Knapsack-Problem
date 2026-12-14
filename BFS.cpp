#include <algorithm>
#include <chrono>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <queue>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

struct Item {
    int index;
    long long weight;
    long long profit;
};

struct Instance {
    std::string instance_id;
    std::string family;
    int n;
    int replicate;
    long long capacity;
    std::vector<Item> items;

    Instance() : n(0), replicate(0), capacity(0) {}
};

struct BfsResult {
    long long max_profit;
    long long total_weight;
    std::vector<int> selected_item_indices;
    double elapsed_ms;
    size_t nodes_generated;
    bool capped;
    bool timed_out;

    BfsResult()
        : max_profit(0),
          total_weight(0),
          elapsed_ms(0.0),
          nodes_generated(0),
          capped(false),
          timed_out(false) {}
};

struct BfsNode {
    int level;
    long long weight;
    long long profit;
    int parent;
    bool included_last;
};

// ============================================================================
// Task 1.B: Iterative Breadth-First Search (BFS)
// ============================================================================
BfsResult solve_bfs_iterative(const Instance& inst, size_t max_nodes, double timeout_seconds) {
    auto start = Clock::now();

    BfsResult res;
    std::vector<BfsNode> nodes;
    nodes.reserve(1024);

    std::queue<int> q;
    BfsNode root;
    root.level = 0;
    root.weight = 0;
    root.profit = 0;
    root.parent = -1;
    root.included_last = false;
    nodes.push_back(root);
    q.push(0);

    long long best_profit = 0;
    long long best_weight = 0;
    int best_node_idx = 0;
    size_t pop_counter = 0;

    while (!q.empty() && !res.timed_out) {
        if (nodes.size() >= max_nodes) {
            res.capped = true;
            break;
        }

        size_t level_size = q.size();
        for (size_t i = 0; i < level_size; ++i) {
            if (++pop_counter % 4096 == 0) {
                double elapsed_sec = std::chrono::duration<double>(Clock::now() - start).count();
                if (elapsed_sec >= timeout_seconds) {
                    res.timed_out = true;
                    break;
                }
            }

            int curr_idx = q.front();
            q.pop();

            BfsNode curr = nodes[curr_idx];
            if (curr.profit > best_profit) {
                best_profit = curr.profit;
                best_weight = curr.weight;
                best_node_idx = curr_idx;
            }

            if (curr.level == inst.n) {
                continue;
            }

            const Item& it = inst.items[curr.level];
            int next_level = curr.level + 1;

            // Include item[curr.level]
            if (curr.weight + it.weight <= inst.capacity) {
                if (nodes.size() < max_nodes) {
                    int inc_idx = static_cast<int>(nodes.size());
                    BfsNode inc_node;
                    inc_node.level = next_level;
                    inc_node.weight = curr.weight + it.weight;
                    inc_node.profit = curr.profit + it.profit;
                    inc_node.parent = curr_idx;
                    inc_node.included_last = true;
                    nodes.push_back(inc_node);
                    q.push(inc_idx);
                } else {
                    res.capped = true;
                }
            }

            // Exclude item[curr.level]
            if (nodes.size() < max_nodes) {
                int exc_idx = static_cast<int>(nodes.size());
                BfsNode exc_node;
                exc_node.level = next_level;
                exc_node.weight = curr.weight;
                exc_node.profit = curr.profit;
                exc_node.parent = curr_idx;
                exc_node.included_last = false;
                nodes.push_back(exc_node);
                q.push(exc_idx);
            } else {
                res.capped = true;
            }
        }
    }

    auto end = Clock::now();
    res.nodes_generated = nodes.size();

    if (res.timed_out) {
        res.elapsed_ms = -1.0;
        return res;
    }

    std::vector<int> chosen;
    int walk = best_node_idx;
    while (walk > 0) {
        const BfsNode& node = nodes[walk];
        if (node.included_last) {
            chosen.push_back(inst.items[node.level - 1].index);
        }
        walk = node.parent;
    }
    std::reverse(chosen.begin(), chosen.end());

    res.elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
    res.max_profit = best_profit;
    res.total_weight = best_weight;
    res.selected_item_indices = chosen;
    return res;
}

// ============================================================================
// <dirent.h> Folder & CSV Helpers
// ============================================================================
static std::string trim(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

static std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> cols;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
        cols.push_back(trim(cell));
    }
    return cols;
}

static bool is_directory_path(const std::string& path) {
    struct stat info;
    if (stat(path.c_str(), &info) != 0) return false;
    return (info.st_mode & S_IFDIR) != 0;
}

static bool ends_with(const std::string& str, const std::string& suffix) {
    if (suffix.size() > str.size()) return false;
    return str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static std::vector<std::string> list_subfolders(const std::string& root) {
    std::vector<std::string> folders;
    DIR* dir = opendir(root.c_str());
    if (!dir) return folders;

    struct dirent* entry;
    while ((entry = readdir(dir)) != NULL) {
        std::string name = entry->d_name;
        if (name == "." || name == "..") continue;
        std::string full_path = root + "/" + name;
        if (is_directory_path(full_path)) {
            folders.push_back(full_path);
        }
    }
    closedir(dir);
    std::sort(folders.begin(), folders.end());
    return folders;
}

static void find_csv_files(const std::string& folder, std::string& instances_csv, std::string& items_csv) {
    instances_csv.clear();
    items_csv.clear();

    DIR* dir = opendir(folder.c_str());
    if (!dir) return;

    struct dirent* entry;
    while ((entry = readdir(dir)) != NULL) {
        std::string fname = entry->d_name;
        if (fname == "." || fname == "..") continue;
        std::string full_path = folder + "/" + fname;
        if (!is_directory_path(full_path) && ends_with(fname, ".csv")) {
            if (fname.compare(0, 10, "instances_") == 0) {
                instances_csv = full_path;
            } else if (fname.compare(0, 6, "items_") == 0) {
                items_csv = full_path;
            }
        }
    }
    closedir(dir);
}

static std::string get_basename(const std::string& path) {
    size_t pos = path.find_last_of("\\/");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

static std::vector<Instance> load_dataset_folder(const std::string& folder) {
    std::string instances_file, items_file;
    find_csv_files(folder, instances_file, items_file);
    if (instances_file.empty() || items_file.empty()) {
        return std::vector<Instance>();
    }

    std::unordered_map<std::string, Instance> inst_map;
    std::vector<std::string> order;

    std::ifstream fin_inst(instances_file.c_str());
    std::string line;
    bool header_skipped = false;
    while (std::getline(fin_inst, line)) {
        if (trim(line).empty()) continue;
        if (!header_skipped) { header_skipped = true; continue; }
        std::vector<std::string> cols = split_csv_line(line);
        if (cols.size() < 5) continue;

        Instance inst;
        inst.instance_id = cols[0];
        inst.family = cols[1];
        inst.n = std::stoi(cols[2]);
        inst.replicate = std::stoi(cols[3]);
        inst.capacity = std::stoll(cols[4]);
        order.push_back(inst.instance_id);
        inst_map[inst.instance_id] = inst;
    }

    std::ifstream fin_items(items_file.c_str());
    header_skipped = false;
    while (std::getline(fin_items, line)) {
        if (trim(line).empty()) continue;
        if (!header_skipped) { header_skipped = true; continue; }
        std::vector<std::string> cols = split_csv_line(line);
        if (cols.size() < 4) continue;

        std::unordered_map<std::string, Instance>::iterator it = inst_map.find(cols[0]);
        if (it != inst_map.end()) {
            Item item;
            item.index = std::stoi(cols[1]);
            item.weight = std::stoll(cols[2]);
            item.profit = std::stoll(cols[3]);
            it->second.items.push_back(item);
        }
    }

    std::vector<Instance> result;
    result.reserve(order.size());
    for (size_t i = 0; i < order.size(); ++i) {
        result.push_back(inst_map[order[i]]);
    }
    return result;
}

int main() {
    std::string dataset_root = "knapsack_dataset_students";
    std::vector<std::string> subfolders = list_subfolders(dataset_root);
    if (subfolders.empty()) {
        std::cerr << "Error: Cannot find subfolders in '" << dataset_root
                  << "'. Check your working directory.\n";
        return 1;
    }

    std::ofstream csv_out("results_task1b_bfs.csv");
    csv_out << "folder,instance_id,family,n,capacity,max_profit,total_weight,nodes_generated,time_ms,capped,selected_items\n";

    const size_t MAX_BFS_NODES = 10000000ULL;
    const double TIMEOUT_SEC = 5.0;

    for (size_t s = 0; s < subfolders.size(); ++s) {
        std::vector<Instance> instances = load_dataset_folder(subfolders[s]);
        if (instances.empty()) continue;

        std::cout << "=== [Task 1.B BFS] Folder: " << get_basename(subfolders[s])
                  << " (" << instances.size() << " instances) ===\n";

        for (size_t i = 0; i < instances.size(); ++i) {
            const Instance& inst = instances[i];
            BfsResult res = solve_bfs_iterative(inst, MAX_BFS_NODES, TIMEOUT_SEC);

            if (i < 3) {
                std::cout << "  " << inst.instance_id << " (n=" << inst.n << ", W=" << inst.capacity << ") -> ";
                if (res.timed_out) {
                    std::cout << "TIMEOUT (nodes=" << res.nodes_generated << ")\n";
                } else {
                    std::cout << "profit=" << res.max_profit
                              << ", weight=" << res.total_weight
                              << ", nodes=" << res.nodes_generated
                              << ", time=" << res.elapsed_ms << " ms"
                              << (res.capped ? " [CAPPED]" : "") << "\n";
                }
            }

            csv_out << get_basename(subfolders[s]) << ","
                    << inst.instance_id << ","
                    << inst.family << ","
                    << inst.n << ","
                    << inst.capacity << ",";

            if (res.timed_out) {
                csv_out << "TIMEOUT,TIMEOUT," << res.nodes_generated << ",TIMEOUT,0,\"TIMEOUT\"\n";
            } else {
                csv_out << res.max_profit << ","
                        << res.total_weight << ","
                        << res.nodes_generated << ","
                        << res.elapsed_ms << ","
                        << (res.capped ? 1 : 0) << ",\"";
                for (size_t k = 0; k < res.selected_item_indices.size(); ++k) {
                    if (k > 0) csv_out << ";";
                    csv_out << res.selected_item_indices[k];
                }
                csv_out << "\"\n";
            }
        }
    }

    std::cout << "\nFinished Task 1.B (BFS). Saved to results_task1b_bfs.csv\n";
    return 0;
}

