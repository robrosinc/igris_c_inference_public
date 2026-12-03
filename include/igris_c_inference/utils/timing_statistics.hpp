#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace igris_c_inference {

// Nearest-rank quantiles over a bounded reporting window. The owner handles
// synchronization; sorting happens only when the diagnostic timer fires.
class TimingStatistics {
public:
  void add(double milliseconds) {
    if (!std::isfinite(milliseconds) || milliseconds < 0.)
      return;
    if (samples_.size() == 4096)
      samples_.pop_front();
    samples_.push_back(milliseconds);
  }
  void clear() { samples_.clear(); }
  static std::string header() {
    std::ostringstream out;
    out << "  " << std::left << std::setw(24) << "Timing (ms)" << std::right
        << std::setw(6) << "N" << std::setw(9) << "p50" << std::setw(9) << "p95"
        << std::setw(9) << "p99" << std::setw(9) << "max";
    return out.str();
  }
  std::string row(const std::string &label) const {
    std::ostringstream out;
    out << "  " << std::left << std::setw(24) << label << std::right
        << std::setw(6) << samples_.size();
    if (samples_.empty()) {
      for (int i = 0; i < 4; ++i)
        out << std::setw(9) << "--";
      return out.str();
    }
    std::vector<double> ordered(samples_.begin(), samples_.end());
    std::sort(ordered.begin(), ordered.end());
    const auto percentile = [&](double p) {
      return ordered[static_cast<std::size_t>(std::ceil(p * ordered.size())) -
                     1];
    };
    out << std::fixed << std::setprecision(2) << std::setw(9) << percentile(.5)
        << std::setw(9) << percentile(.95) << std::setw(9) << percentile(.99)
        << std::setw(9) << ordered.back();
    return out.str();
  }

private:
  std::deque<double> samples_;
};
} // namespace igris_c_inference
