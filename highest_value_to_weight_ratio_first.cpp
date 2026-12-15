#include <algorithm>
#include <chrono>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>
#include <windows.h>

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

struct SelectedFraction {
    int index;
    double fraction;
};

struct FractionalResult {
    double max_profit;
    double total_weight;
    std::vector<SelectedFraction> selected_items;
    double elapsed_ms;

    FractionalResult() : max_profit(0.0), total_weight(0.0), elapsed_ms(0.0) {}
};

// ============================================================================
// Fractional Knapsack - Strategy 3: Highest Value-to-Weight Ratio First
// ============================================================================
class FractionalKnapsackStrategy3Solver {
public:
    explicit FractionalKnapsackStrategy3Solver(const Instance& inst) : inst_(inst) {}

    FractionalResult solve() {
        auto start = Clock::now();

        std::vector<Item> sorted_items = inst_.items;

        std::sort(sorted_items.begin(), sorted_items.end(),
                  [](const Item& a, const Item& b) {
                      if (a.weight == 0 && b.weight != 0) return true;
                      if (a.weight != 0 && b.weight == 0) return false;
                      if (a.weight == 0 && b.weight == 0) return a.profit > b.profit;

                      __int128 lhs = static_cast<__int128>(a.profit) * b.weight;
                      __int128 rhs = static_cast<__int128>(b.profit) * a.weight;
                      if (lhs != rhs) return lhs > rhs;

                      if (a.weight != b.weight) return a.weight < b.weight;
                      return a.profit > b.profit;
                  });

        double total_profit = 0.0;
        double used_weight = 0.0;
        long long rem_cap = inst_.capacity;
        std::vector<SelectedFraction> chosen;

        for (size_t i = 0; i < sorted_items.size() && rem_cap > 0; ++i) {
            if (sorted_items[i].weight <= 0) {
                if (sorted_items[i].profit > 0) {
                    total_profit += static_cast<double>(sorted_items[i].profit);
                    chosen.push_back({sorted_items[i].index, 1.0});
                }
                continue;
            }

            if (sorted_items[i].weight <= rem_cap) {
                rem_cap -= sorted_items[i].weight;
                used_weight += static_cast<double>(sorted_items[i].weight);
                total_profit += static_cast<double>(sorted_items[i].profit);
                chosen.push_back({sorted_items[i].index, 1.0});
            } else {
                double frac = static_cast<double>(rem_cap) / static_cast<double>(sorted_items[i].weight);
                total_profit += static_cast<double>(sorted_items[i].profit) * frac;
                used_weight += static_cast<double>(rem_cap);
                chosen.push_back({sorted_items[i].index, frac});
                rem_cap = 0;
            }
        }

        auto end = Clock::now();

        FractionalResult res;
        res.max_profit = total_profit;
        res.total_weight = used_weight;
        res.selected_items = chosen;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
        return res;
    }

private:
    const Instance& inst_;
};

// ============================================================================
// Helpers
// ============================================================================
static std::string get_exe_dir() {
    char buffer[MAX_PATH];
    DWORD len = GetModuleFileNameA(NULL, buffer, MAX_PATH);
    if (len == 0) return ".";
    std::string path(buffer, len);
    size_t pos = path.find_last_of("\\/");
    if (pos == std::string::npos) return ".";
    return path.substr(0, pos);
}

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
    std::string exe_dir = get_exe_dir();
    std::string dataset_root = exe_dir + "/knapsack_dataset_students";
    if (list_subfolders(dataset_root).empty()) {
        dataset_root = exe_dir + "/../knapsack_dataset_students";
    }
    if (list_subfolders(dataset_root).empty()) {
        dataset_root = "knapsack_dataset_students";
    }
    if (list_subfolders(dataset_root).empty()) {
        dataset_root = ".";
    }

    std::vector<std::string> subfolders = list_subfolders(dataset_root);
    if (subfolders.empty()) {
        std::cerr << "Error: Cannot find dataset subfolders in '" << dataset_root
                  << "'. Check the dataset location.\n";
        return 1;
    }

    std::ofstream csv_out("results_task3_fractional_greedy3.csv");
    if (!csv_out.is_open()) {
        std::cerr << "Error: Could not open 'results_task3_fractional_greedy3.csv' for writing.\n";
        return 1;
    }

    csv_out << "folder,instance_id,family,n,capacity,max_profit,total_weight,time_ms,selected_items\n";

    for (size_t s = 0; s < subfolders.size(); ++s) {
        std::vector<Instance> instances = load_dataset_folder(subfolders[s]);
        if (instances.empty()) continue;

        std::cout << "=== [Algorithm 8: Fractional Strategy 3 - Highest Ratio] Folder: " << get_basename(subfolders[s])
                  << " (" << instances.size() << " instances) ===\n";

        for (size_t i = 0; i < instances.size(); ++i) {
            const Instance& inst = instances[i];
            FractionalKnapsackStrategy3Solver solver(inst);
            FractionalResult res = solver.solve();

            if (i < 3) {
                std::cout << "  " << inst.instance_id << " (n=" << inst.n << ", W=" << inst.capacity << ") -> "
                          << "profit=" << std::fixed << std::setprecision(2) << res.max_profit
                          << ", weight=" << res.total_weight
                          << ", time=" << std::setprecision(6) << res.elapsed_ms << " ms\n";
            }

            csv_out << get_basename(subfolders[s]) << ","
                    << inst.instance_id << ","
                    << inst.family << ","
                    << inst.n << ","
                    << inst.capacity << ","
                    << std::fixed << std::setprecision(4) << res.max_profit << ","
                    << std::fixed << std::setprecision(4) << res.total_weight << ","
                    << std::fixed << std::setprecision(6) << res.elapsed_ms << ",\"";
            for (size_t k = 0; k < res.selected_items.size(); ++k) {
                if (k > 0) csv_out << ";";
                csv_out << res.selected_items[k].index << ":"
                        << std::fixed << std::setprecision(6) << res.selected_items[k].fraction;
            }
            csv_out << "\"\n";
        }
    }

    csv_out.close();
    std::cout << "\nFinished Algorithm 8 (Strategy 3: Highest Value-to-Weight Ratio First). Saved to results_task3_fractional_greedy3.csv\n";
    return 0;
}
