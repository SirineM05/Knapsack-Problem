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

struct Knapsack01Result {
    double maxValue;
    vector<int> selectedItemIds;
    double avgExecutionTimeMs;
};

pair<double, vector<int>> solveBottomUpOnce(int W, const vector<Item>& items) {
    int n = items.size();
    vector<vector<double>> dp(n + 1, vector<double>(W + 1, 0.0));

    for (int i = 1; i <= n; ++i) {
        int wt = items[i - 1].weight;
        double val = items[i - 1].value;
        for (int w = 0; w <= W; ++w) {
            if (wt <= w) {
                dp[i][w] = max(dp[i - 1][w], val + dp[i - 1][w - wt]);
            } else {
                dp[i][w] = dp[i - 1][w];
            }
        }
    }

   
    vector<int> selectedIds;
    int w = W;
    for (int i = n; i > 0 && w > 0; --i) {
        if (dp[i][w] != dp[i - 1][w]) {
            selectedIds.push_back(items[i - 1].id);
            w -= items[i - 1].weight;
        }
    }
    reverse(selectedIds.begin(), selectedIds.end());

    return {dp[n][W], selectedIds};
}


Knapsack01Result runExperiment_Algo5(int W, const vector<Item>& items, int numRuns = 10) {
    double totalTimeMs = 0.0;
    pair<double, vector<int>> lastResult;

    for (int r = 0; r < numRuns; ++r) {
        auto start = high_resolution_clock::now();
        lastResult = solveBottomUpOnce(W, items);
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

    int repetitions = 10; //
    Knapsack01Result result = runExperiment_Algo5(W, items, repetitions);

    cout << "=== Algorithm 5: Bottom-Up DP (0/1 Knapsack) ===" << endl;
    cout << "Optimal Max Value : " << result.maxValue << endl;
    cout << "Selected Item IDs : ";
    for (int id : result.selectedItemIds) {
        cout << id << " ";
    }
    cout << "\nAverage Time (" << repetitions << " runs): " 
         << fixed << setprecision(5) << result.avgExecutionTimeMs << " ms" << endl;

    return 0;
}