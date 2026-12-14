#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <iomanip>

using namespace std;
using namespace std::chrono;

struct Item {
    int id;
    int weight;
    double value;
};

struct SelectedFraction {
    int itemId;
    double fraction;
};

struct FractionalResult {
    double totalValue;
    vector<SelectedFraction> selectedItems;
    double avgExecutionTimeMs;
};

// 
pair<double, vector<SelectedFraction>> solveStrategy1Once(int W, vector<Item> items) {
    //
    sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return a.value > b.value;
    });

    double totalValue = 0.0;
    int remainingCapacity = W;
    vector<SelectedFraction> selected;

    for (const auto& item : items) {
        if (remainingCapacity == 0) break;

        if (item.weight <= remainingCapacity) {
            remainingCapacity -= item.weight;
            totalValue += item.value;
            selected.push_back({item.id, 1.0});
        } else {
            double fraction = static_cast<double>(remainingCapacity) / item.weight;
            totalValue += item.value * fraction;
            selected.push_back({item.id, fraction});
            remainingCapacity = 0;
        }
    }

    return {totalValue, selected};
}

// 
FractionalResult runExperiment_Algo6(int W, const vector<Item>& items, int numRuns = 10) {
    double totalTimeMs = 0.0;
    pair<double, vector<SelectedFraction>> lastResult;

    for (int r = 0; r < numRuns; ++r) {
        auto start = high_resolution_clock::now();
        lastResult = solveStrategy1Once(W, items);
        auto stop = high_resolution_clock::now();
        totalTimeMs += duration<double, milli>(stop - start).count();
    }

    return {lastResult.first, lastResult.second, totalTimeMs / numRuns};
}

int main() {
    int W = 50;
    vector<Item> items = {
        {1, 10, 60.0},
        {2, 20, 100.0},
        {3, 30, 120.0}
    };

    int repetitions = 10;
    FractionalResult result = runExperiment_Algo6(W, items, repetitions);

    cout << "=== Algorithm 6: Greedy Strategy 1 (Highest Value First) ===" << endl;
    cout << "Total Value Achieved : " << result.totalValue << endl;
    cout << "Selected Items (ID : Fraction) : ";
    for (const auto& sel : result.selectedItems) {
        cout << "[" << sel.itemId << " : " << fixed << setprecision(2) << sel.fraction << "] ";
    }
    cout << "\nAverage Time (" << repetitions << " runs): " 
         << fixed << setprecision(5) << result.avgExecutionTimeMs << " ms" << endl;

    return 0;
}