// Small no-intercept magnetic calibration. stdin: n p relative_ridge, then n rows
// [p physical tensor contractions, reference - base] (ppm). Output: p weights.
// Orthogonal Givens updates avoid squaring the condition number of the nearly
// collinear compensated and susceptibility channels. No test-set statistics.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    int n, p;
    double ridge;
    if (!(std::cin >> n >> p >> ridge) || n < p || p < 1 || !std::isfinite(ridge) || ridge < 0)
        return 1;
    std::vector<std::vector<double>> rows(n, std::vector<double>(p + 1));
    std::vector<double> norm(p);
    for (auto &row : rows) {
        for (auto &x : row)
            if (!(std::cin >> x) || !std::isfinite(x)) return 1;
        for (int j = 0; j < p; ++j) norm[j] = std::hypot(norm[j], row[j]);
    }
    // Minimise ||Xw-y||^2 + ridge * sum_j ||X_j||^2 w_j^2. No centring.
    std::vector<std::vector<double>> r(p, std::vector<double>(p + 1));
    for (int j = 0; j < p; ++j) {
        if (norm[j] == 0) return 2;
        r[j][j] = std::sqrt(ridge);
    }
    for (auto &row : rows) {
        for (int j = 0; j < p; ++j) row[j] /= norm[j];
        for (int j = 0; j < p; ++j) {
            if (row[j] == 0) continue;
            const double h = std::hypot(r[j][j], row[j]);
            const double c = r[j][j] / h, s = row[j] / h;
            for (int k = j; k <= p; ++k) {
                const double t = c * r[j][k] + s * row[k];
                row[k] = c * row[k] - s * r[j][k];
                r[j][k] = t;
            }
        }
    }
    std::vector<double> w(p);
    for (int j = p - 1; j >= 0; --j) {
        if (r[j][j] < 1e-12) return 2;
        double t = r[j][p];
        for (int k = j + 1; k < p; ++k) t -= r[j][k] * w[k];
        w[j] = t / r[j][j];
    }
    std::cout << std::setprecision(17);
    for (int j = 0; j < p; ++j) std::cout << w[j] / norm[j] << '\n';
}
