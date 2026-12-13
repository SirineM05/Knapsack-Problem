#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace std;

struct Item {
    int item_index;
    int weight;
    int profit;
};

struct InstanceData {
    string instance_id;
    string family;
    int n;
    int replicate;
    int capacity;
    vector<int> weights;
    vector<int> values;
};

struct AlgoRunResult {
    bool timed_out = false;
    long long best_val = 0;
    vector<int> best_items;
    double avg_ms = 0.0;
};

// ==========================================
// RECURSIVE DFS
// ==========================================
void dfsRecursiveHelper(
    int i,
    long long cur_w,
    long long cur_v,
    vector<int>& chosen,
    const vector<int>& weights,
    const vector<int>& values,
    long long W,
    long long& best_val,
    vector<int>& best_items,
    const chrono::steady_clock::time_point& deadline,
    bool& timed_out
) {
    if (timed_out) return;

    if (chrono::steady_clock::now() >= deadline) {
        timed_out = true;
        return;
    }

    int n = static_cast<int>(weights.size());
    if (i == n) {
        if (cur_v > best_val) {
            best_val = cur_v;
            best_items = chosen;
        }
        return;
    }

    // Inclure l'objet i si la capacite le permet
    if (cur_w + weights[i] <= W) {
        chosen.push_back(i);
        dfsRecursiveHelper(
            i + 1,
            cur_w + weights[i],
            cur_v + values[i],
            chosen,
            weights,
            values,
            W,
            best_val,
            best_items,
            deadline,
            timed_out
        );
        chosen.pop_back();
    }

    if (timed_out) return;

    // Exclure l'objet i
    dfsRecursiveHelper(
        i + 1,
        cur_w,
        cur_v,
        chosen,
        weights,
        values,
        W,
        best_val,
        best_items,
        deadline,
        timed_out
    );
}

AlgoRunResult runDfsRecursiveWithTimeout(
    const vector<int>& weights,
    const vector<int>& values,
    int W,
    int repeats,
    double timeout_seconds
) {
    AlgoRunResult res;
    double total_ms = 0.0;

    for (int r = 0; r < repeats; ++r) {
        long long best_val = 0;
        vector<int> best_items;
        vector<int> chosen;
        chosen.reserve(weights.size());
        bool timed_out = false;

        auto start = chrono::steady_clock::now();
        auto deadline = start + chrono::duration<double>(timeout_seconds);

        dfsRecursiveHelper(
            0, 0, 0, chosen, weights, values,
            static_cast<long long>(W), best_val, best_items, deadline, timed_out
        );

        auto end = chrono::steady_clock::now();
        double elapsed_ms = chrono::duration<double, milli>(end - start).count();

        if (timed_out) {
            res.timed_out = true;
            res.avg_ms = -1.0;
            return res;
        }

        total_ms += elapsed_ms;
        res.best_val = best_val;
        res.best_items = move(best_items);
    }

    res.avg_ms = total_ms / repeats;
    return res;
}

// ==========================================
// LECTURE DES FICHIERS CSV
// ==========================================
string trim(const string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

vector<string> splitCsvLine(const string& line) {
    vector<string> tokens;
    stringstream ss(line);
    string item;
    while (getline(ss, item, ',')) {
        tokens.push_back(trim(item));
    }
    return tokens;
}

map<string, InstanceData> loadInstancesCsv(const fs::path& inst_path) {
    map<string, InstanceData> instances;
    ifstream file(inst_path);
    if (!file.is_open()) {
        cerr << "Erreur d'ouverture : " << inst_path << "\n";
        return instances;
    }

    string line;
    bool first_line = true;
    while (getline(file, line)) {
        line = trim(line);
        if (line.empty()) continue;
        if (first_line) {
            first_line = false;
            continue;
        }

        auto cols = splitCsvLine(line);
        if (cols.size() < 5) continue;

        InstanceData inst;
        inst.instance_id = cols[0];
        inst.family = cols[1];
        inst.n = stoi(cols[2]);
        inst.replicate = stoi(cols[3]);
        inst.capacity = stoi(cols[4]);
        instances[inst.instance_id] = inst;
    }
    return instances;
}

void attachItemsCsv(const fs::path& items_path, map<string, InstanceData>& instances) {
    ifstream file(items_path);
    if (!file.is_open()) {
        cerr << "Erreur d'ouverture : " << items_path << "\n";
        return;
    }

    map<string, vector<Item>> grouped_items;
    string line;
    bool first_line = true;
    while (getline(file, line)) {
        line = trim(line);
        if (line.empty()) continue;
        if (first_line) {
            first_line = false;
            continue;
        }

        auto cols = splitCsvLine(line);
        if (cols.size() < 4) continue;

        Item it;
        it.item_index = stoi(cols[1]);
        it.weight = stoi(cols[2]);
        it.profit = stoi(cols[3]);
        grouped_items[cols[0]].push_back(it);
    }

    for (auto& [inst_id, items] : grouped_items) {
        auto it_inst = instances.find(inst_id);
        if (it_inst == instances.end()) continue;

        sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            return a.item_index < b.item_index;
        });

        it_inst->second.weights.clear();
        it_inst->second.values.clear();
        it_inst->second.weights.reserve(items.size());
        it_inst->second.values.reserve(items.size());

        for (const auto& it : items) {
            it_inst->second.weights.push_back(it.weight);
            it_inst->second.values.push_back(it.profit);
        }
    }
}

string joinItems(const vector<int>& items) {
    ostringstream oss;
    for (size_t i = 0; i < items.size(); ++i) {
        oss << items[i];
        if (i + 1 < items.size()) oss << ";";
    }
    return oss.str();
}

int main() {
    const int REPEATS = 3;
    const double TIMEOUT_SEC = 5.0;

    fs::path instances_file;
    fs::path items_file;

    for (const auto& entry : fs::directory_iterator(".")) {
        if (!entry.is_regular_file()) continue;
        string fname = entry.path().filename().string();
        if (fname.rfind("instances_", 0) == 0 && entry.path().extension() == ".csv") {
            instances_file = entry.path();
        } else if (fname.rfind("items_", 0) == 0 && entry.path().extension() == ".csv") {
            items_file = entry.path();
        }
    }

    if (instances_file.empty() || items_file.empty()) {
        cerr << "Fichiers instances_*.csv ou items_*.csv introuvables dans le dossier courant.\n";
        return 1;
    }

    cout << "[RECURSIVE DFS]\n";
    cout << "Fichier instances : " << instances_file.filename().string() << "\n";
    cout << "Fichier items     : " << items_file.filename().string() << "\n\n";

    auto instances = loadInstancesCsv(instances_file);
    attachItemsCsv(items_file, instances);

    ofstream out_csv("results_dfs_recursive.csv");
    out_csv << "instance_id,family,n,capacity,best_val,avg_ms,selected_items\n";

    for (const auto& [id, inst] : instances) {
        if (inst.weights.empty()) continue;

        AlgoRunResult res = runDfsRecursiveWithTimeout(
            inst.weights, inst.values, inst.capacity, REPEATS, TIMEOUT_SEC
        );

        cout << fixed << setprecision(3);
        cout << id << " (n=" << inst.n << ", W=" << inst.capacity << ") -> ";
        if (res.timed_out) {
            cout << "TIMEOUT\n";
        } else {
            cout << "val=" << res.best_val << " (" << res.avg_ms << " ms)\n";
        }

        out_csv << id << ","
                << inst.family << ","
                << inst.n << ","
                << inst.capacity << ","
                << (res.timed_out ? "TIMEOUT" : to_string(res.best_val)) << ","
                << (res.timed_out ? "TIMEOUT" : to_string(res.avg_ms)) << ","
                << "\"" << (res.timed_out ? "TIMEOUT" : joinItems(res.best_items)) << "\"\n";
    }

    out_csv.close();
    cout << "\nResultats enregistres dans results_dfs_recursive.csv\n";
    return 0;
}
