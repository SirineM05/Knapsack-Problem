#include <algorithm>
#include <chrono>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stack>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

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

    InstanceData() : n(0), replicate(0), capacity(0) {}
};

struct DatasetPair {
    string dir_path;
    string instances_file;
    string items_file;
};

struct AlgoRunResult {
    bool timed_out;
    long long best_val;
    vector<int> best_items;
    double avg_ms;

    AlgoRunResult() : timed_out(false), best_val(0), avg_ms(0.0) {}
};

struct SearchState {
    int i;
    long long cur_w;
    long long cur_v;
    vector<int> chosen;
};

// ==========================================
// ITERATIVE DFS (avec pile explicite)
// ==========================================
AlgoRunResult runDfsIterativeWithTimeout(
    const vector<int>& weights,
    const vector<int>& values,
    int W,
    int repeats,
    double timeout_seconds
) {
    AlgoRunResult res;
    double total_ms = 0.0;
    int n = static_cast<int>(weights.size());

    for (int r = 0; r < repeats; ++r) {
        long long best_val = 0;
        vector<int> best_items;

        stack<SearchState> st;
        SearchState root_state;
        root_state.i = 0;
        root_state.cur_w = 0;
        root_state.cur_v = 0;
        st.push(root_state);

        auto start = chrono::steady_clock::now();
        auto deadline = start + chrono::duration<double>(timeout_seconds);
        int step_counter = 0;
        bool timed_out = false;

        while (!st.empty()) {
            if (++step_counter % 4096 == 0) {
                if (chrono::steady_clock::now() >= deadline) {
                    timed_out = true;
                    break;
                }
            }

            SearchState curr = st.top();
            st.pop();

            if (curr.i == n) {
                if (curr.cur_v > best_val) {
                    best_val = curr.cur_v;
                    best_items = curr.chosen;
                }
            } else {
                // Exclure l'objet curr.i
                SearchState exc_state;
                exc_state.i = curr.i + 1;
                exc_state.cur_w = curr.cur_w;
                exc_state.cur_v = curr.cur_v;
                exc_state.chosen = curr.chosen;
                st.push(exc_state);

                // Inclure l'objet curr.i si la capacite le permet
                if (curr.cur_w + weights[curr.i] <= W) {
                    SearchState inc_state;
                    inc_state.i = curr.i + 1;
                    inc_state.cur_w = curr.cur_w + weights[curr.i];
                    inc_state.cur_v = curr.cur_v + values[curr.i];
                    inc_state.chosen = curr.chosen;
                    inc_state.chosen.push_back(curr.i);
                    st.push(inc_state);
                }
            }
        }

        auto end = chrono::steady_clock::now();
        double elapsed_ms = chrono::duration<double, milli>(end - start).count();

        if (timed_out) {
            res.timed_out = true;
            res.avg_ms = -1.0;
            return res;
        }

        total_ms += elapsed_ms;
        res.best_val = best_val;
        res.best_items = best_items;
    }

    res.avg_ms = total_ms / repeats;
    return res;
}

// ==========================================
// <dirent.h> & LECTURE DES FICHIERS CSV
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

bool isDirectoryPath(const string& path) {
    struct stat info;
    if (stat(path.c_str(), &info) != 0) return false;
    return (info.st_mode & S_IFDIR) != 0;
}

bool endsWith(const string& str, const string& suffix) {
    if (suffix.size() > str.size()) return false;
    return str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool startsWith(const string& str, const string& prefix) {
    if (prefix.size() > str.size()) return false;
    return str.compare(0, prefix.size(), prefix) == 0;
}

string joinPath(const string& dir, const string& name) {
    if (dir.empty() || dir == ".") return name;
    char last = dir[dir.size() - 1];
    if (last == '/' || last == '\\') return dir + name;
    return dir + "/" + name;
}

void collectDatasetPairsRecursive(const string& dir_path, vector<DatasetPair>& pairs) {
    DIR* dir = opendir(dir_path.c_str());
    if (!dir) return;

    string local_instances;
    string local_items;
    vector<string> subdirs;

    struct dirent* entry;
    while ((entry = readdir(dir)) != NULL) {
        string fname = entry->d_name;
        if (fname == "." || fname == "..") continue;

        string full_path = joinPath(dir_path, fname);
        if (isDirectoryPath(full_path)) {
            subdirs.push_back(full_path);
        } else if (endsWith(fname, ".csv")) {
            if (startsWith(fname, "instances_")) {
                local_instances = full_path;
            } else if (startsWith(fname, "items_")) {
                local_items = full_path;
            }
        }
    }
    closedir(dir);

    if (!local_instances.empty() && !local_items.empty()) {
        DatasetPair dp;
        dp.dir_path = dir_path;
        dp.instances_file = local_instances;
        dp.items_file = local_items;
        pairs.push_back(dp);
    }

    sort(subdirs.begin(), subdirs.end());
    for (size_t i = 0; i < subdirs.size(); ++i) {
        collectDatasetPairsRecursive(subdirs[i], pairs);
    }
}

bool compareItemsByIndex(const Item& a, const Item& b) {
    return a.item_index < b.item_index;
}

map<string, InstanceData> loadInstancesCsv(const string& inst_path) {
    map<string, InstanceData> instances;
    ifstream file(inst_path.c_str());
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

        vector<string> cols = splitCsvLine(line);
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

void attachItemsCsv(const string& items_path, map<string, InstanceData>& instances) {
    ifstream file(items_path.c_str());
    if (!file.is_open()) {
        cerr << "Erreur d'ouverture : " << items_path << "\n";
        return;
    }

    map<string, vector<Item> > grouped_items;
    string line;
    bool first_line = true;
    while (getline(file, line)) {
        line = trim(line);
        if (line.empty()) continue;
        if (first_line) {
            first_line = false;
            continue;
        }

        vector<string> cols = splitCsvLine(line);
        if (cols.size() < 4) continue;

        Item it;
        it.item_index = stoi(cols[1]);
        it.weight = stoi(cols[2]);
        it.profit = stoi(cols[3]);
        grouped_items[cols[0]].push_back(it);
    }

    for (map<string, vector<Item> >::iterator grp_it = grouped_items.begin();
         grp_it != grouped_items.end(); ++grp_it) {
        map<string, InstanceData>::iterator inst_it = instances.find(grp_it->first);
        if (inst_it == instances.end()) continue;

        vector<Item>& items = grp_it->second;
        sort(items.begin(), items.end(), compareItemsByIndex);

        inst_it->second.weights.clear();
        inst_it->second.values.clear();
        inst_it->second.weights.reserve(items.size());
        inst_it->second.values.reserve(items.size());

        for (size_t k = 0; k < items.size(); ++k) {
            inst_it->second.weights.push_back(items[k].weight);
            inst_it->second.values.push_back(items[k].profit);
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

    vector<DatasetPair> dataset_pairs;
    collectDatasetPairsRecursive(".", dataset_pairs);

    if (dataset_pairs.empty()) {
        cerr << "Aucun couple instances_*.csv / items_*.csv trouve dans le dossier courant ou ses sous-dossiers.\n";
        return 1;
    }

    cout << "[ITERATIVE DFS]\n";
    cout << "Nombre de dossiers/datasets trouves : " << dataset_pairs.size() << "\n\n";

    ofstream out_csv("results_dfs_iterative.csv");
    out_csv << "dataset_dir,instance_id,family,n,capacity,best_val,avg_ms,selected_items\n";

    for (size_t d = 0; d < dataset_pairs.size(); ++d) {
        const DatasetPair& dp = dataset_pairs[d];
        cout << "--- Dossier : " << dp.dir_path << " ---\n";
        cout << "Fichier instances : " << dp.instances_file << "\n";
        cout << "Fichier items     : " << dp.items_file << "\n";

        map<string, InstanceData> instances = loadInstancesCsv(dp.instances_file);
        attachItemsCsv(dp.items_file, instances);

        for (map<string, InstanceData>::const_iterator it = instances.begin();
             it != instances.end(); ++it) {
            const string& id = it->first;
            const InstanceData& inst = it->second;
            if (inst.weights.empty()) continue;

            AlgoRunResult res = runDfsIterativeWithTimeout(
                inst.weights, inst.values, inst.capacity, REPEATS, TIMEOUT_SEC
            );

            cout << fixed << setprecision(3);
            cout << id << " (n=" << inst.n << ", W=" << inst.capacity << ") -> ";
            if (res.timed_out) {
                cout << "TIMEOUT\n";
            } else {
                cout << "val=" << res.best_val << " (" << res.avg_ms << " ms)\n";
            }

            out_csv << "\"" << dp.dir_path << "\","
                    << id << ","
                    << inst.family << ","
                    << inst.n << ","
                    << inst.capacity << ","
                    << (res.timed_out ? "TIMEOUT" : to_string(res.best_val)) << ","
                    << (res.timed_out ? "TIMEOUT" : to_string(res.avg_ms)) << ","
                    << "\"" << (res.timed_out ? "TIMEOUT" : joinItems(res.best_items)) << "\"\n";
        }
        cout << "\n";
    }

    out_csv.close();
    cout << "Resultats enregistres dans results_dfs_iterative.csv\n";
    return 0;
}

