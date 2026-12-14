#include <algorithm>
#include <chrono>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>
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

struct DpResult {
    long long max_profit;
    long long total_weight;
    std::vector<int> selected_item_indices;
    double elapsed_us;
    bool skipped_mem_cap;

    DpResult() : max_profit(0), total_weight(0), elapsed_us(0.0), skipped_mem_cap(false) {}
};

// ============================================================================
// Task 2.B (Algorithm 5): Iterative Dynamic Programming (Bottom-Up Tabulation)
// ============================================================================
class BottomUpKnapsackSolver {
public:
    explicit BottomUpKnapsackSolver(const Instance& inst) : inst_(inst) {}

    DpResult solve() {
        auto start = Clock::now();

        int n = inst_.n;
        long long W = inst_.capacity;
        size_t cap_size = static_cast<size_t>(W);

        // بناء الجدول من الأسفل إلى الأعلى
        std::vector<std::vector<long long>> dp(n + 1, std::vector<long long>(cap_size + 1, 0));

        for (int i = 1; i <= n; ++i) {
            long long wt = inst_.items[i - 1].weight;
            long long val = inst_.items[i - 1].profit;
            for (long long w = 0; w <= W; ++w) {
                size_t cw = static_cast<size_t>(w);
                if (wt <= w) {
                    long long include_val = val + dp[i - 1][static_cast<size_t>(w - wt)];
                    dp[i][cw] = std::max(dp[i - 1][cw], include_val);
                } else {
                    dp[i][cw] = dp[i - 1][cw];
                }
            }
        }

        // التتبع العكسي لاستخراج العناصر المختارة والوزن الكلي
        std::vector<int> chosen;
        long long rem_cap = W;
        long long used_weight = 0;

        for (int i = n; i > 0 && rem_cap > 0; --i) {
            size_t cw = static_cast<size_t>(rem_cap);
            if (dp[i][cw] != dp[i - 1][cw]) {
                chosen.push_back(inst_.items[i - 1].index);
                rem_cap -= inst_.items[i - 1].weight;
                used_weight += inst_.items[i - 1].weight;
            }
        }
        std::reverse(chosen.begin(), chosen.end());

        auto end = Clock::now();

        DpResult res;
        res.max_profit = dp[n][cap_size];
        res.total_weight = used_weight;
        res.selected_item_indices = chosen;
        res.elapsed_us = std::chrono::duration<double, std::micro>(end - start).count();
        return res;
    }

private:
    const Instance& inst_;
};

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
    // ملاحظة مهمة: تأكدي من وضع مجلد البيانات في نفس مسار التشغيل أو تعديل المسار هنا
    std::string dataset_root = "."; 
    std::vector<std::string> subfolders = list_subfolders(dataset_root);
    if (subfolders.empty()) {
        std::cerr << "Error: Cannot find subfolders in '" << dataset_root
                  << "'. Check your working directory.\n";
        return 1;
    }

    std::ofstream csv_out("results_task2b_bottomup_dp.csv");
    csv_out << "folder,instance_id,family,n,capacity,max_profit,total_weight,time_us,skipped_mem_cap,selected_items\n";

    const long long MAX_TABLE_CELLS = 150000000LL;

    for (size_t s = 0; s < subfolders.size(); ++s) {
        std::vector<Instance> instances = load_dataset_folder(subfolders[s]);
        if (instances.empty()) continue;

        std::cout << "=== [Task 2.B Bottom-Up DP] Folder: " << get_basename(subfolders[s])
                  << " (" << instances.size() << " instances) ===\n";

        for (size_t i = 0; i < instances.size(); ++i) {
            const Instance& inst = instances[i];
            DpResult res;

            if (static_cast<long long>(inst.n) * inst.capacity <= MAX_TABLE_CELLS) {
                BottomUpKnapsackSolver solver(inst);
                res = solver.solve();
            } else {
                res.skipped_mem_cap = true;
            }

            if (i < 3) {
                std::cout << "  " << inst.instance_id << " (n=" << inst.n << ", W=" << inst.capacity << ") -> "
                          << "profit=" << res.max_profit
                          << ", weight=" << res.total_weight
                          << ", time=" << res.elapsed_us << " us"
                          << (res.skipped_mem_cap ? " [SKIPPED_MEM_CAP]" : "") << "\n";
            }

            csv_out << get_basename(subfolders[s]) << ","
                    << inst.instance_id << ","
                    << inst.family << ","
                    << inst.n << ","
                    << inst.capacity << ","
                    << res.max_profit << ","
                    << res.total_weight << ","
                    << res.elapsed_us << ","
                    << (res.skipped_mem_cap ? 1 : 0) << ",\"";
            for (size_t k = 0; k < res.selected_item_indices.size(); ++k) {
                if (k > 0) csv_out << ";";
                csv_out << res.selected_item_indices[k];
            }
            csv_out << "\"\n";
        }
    }

    std::cout << "\nFinished Task 2.B (Bottom-Up DP). Saved to results_task2b_bottomup_dp.csv\n";
    return 0;
}