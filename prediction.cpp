#include "glia128.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <span>
#include <vector>

constexpr size_t WINDOW_SIZE		= 8;
constexpr size_t TOP_K_NEIGHBORS	= 5;
constexpr size_t TOTAL_STEPS		= 5000;
constexpr size_t TRAIN_STEPS		= 4980;

constexpr glia128::uint128_t WINDOW_OFFSET = glia128::make_uint128(10, 0);
constexpr glia128::uint128_t TARGET_OFFSET = glia128::make_uint128(20, 0);

struct outcome_record
{
	float next_value;
	float window_norm;
};

// Synthetic non-trivial wave (e.g., periodic thermal/load telemetry)

float synthetic_signal(size_t p_step)
{
	const float t = static_cast<float>(p_step) * 0.15f;

	return std::sin(t) + (0.5f * std::cos(2.0f * t));
}

// L2-normalize an 8-step window so dot product measures shape similarity

std::pair<std::array<float, WINDOW_SIZE>, float> normalize_window(std::span<const float, WINDOW_SIZE> p_raw)
{
	std::array<float, WINDOW_SIZE> r_normed{};

	double l_norm = 0.0f;

	for (float v : p_raw)
	{
		l_norm += v * v;
	}

	float l_normal = static_cast<float>(std::sqrt(l_norm));

	if (l_normal > 1e-6f)
	{
		for (size_t i = 0; i < WINDOW_SIZE; ++i)
		{
			r_normed[i] = p_raw[i] / l_normal;
		}
	}

	return {r_normed, l_normal};
}

int main()
{
	glia128::client l_client;

	if (!l_client.connect("127.0.0.1", glia128::PORT))
	{
		std::cerr << "Failed to connect to glia128 server\n";

		return 1;
	}

	// 1. Generate telemetry samples

	std::vector<float> l_series(TOTAL_STEPS);

	for (size_t i = 0; i < TOTAL_STEPS; ++i)
	{
		l_series[i] = synthetic_signal(i);
	}

	// 2. Store sliding historical windows [t-7 .. t] -> outcome [t+1] in glia128

	const size_t l_sample_count = TRAIN_STEPS - WINDOW_SIZE;

	std::vector<std::array<float, WINDOW_SIZE>> l_windows(l_sample_count);

	std::vector<outcome_record> l_outcomes(l_sample_count);

	for (size_t i = 0; i < l_sample_count; ++i)
	{
		std::span<const float, WINDOW_SIZE> l_slice(&l_series[i], WINDOW_SIZE);

		auto [l_normed, l_norm] = normalize_window(l_slice);

		l_windows[i]	= l_normed;
		l_outcomes[i]	= outcome_record{l_series[i + WINDOW_SIZE], l_norm};
	}

	l_client.write(WINDOW_OFFSET, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(l_windows.data()), l_windows.size() * sizeof(std::array<float, WINDOW_SIZE>)));
	l_client.write(TARGET_OFFSET, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(l_outcomes.data()), l_outcomes.size() * sizeof(outcome_record)));

	std::cout << "Stored " << l_sample_count << " historical windows in glia128.\n\n";

	std::cout << std::fixed << std::setprecision(4);

	// 3. Predict unseen steps (480 .. 489) via TOP_K similarity-weighted interpolation

	std::array<glia128::top_k_entry, TOP_K_NEIGHBORS> l_hits{};

	float l_total_abs_error			= 0.0f;
	float l_total_abs_error_percent	= 0.0f;

	for (size_t t = TRAIN_STEPS; t < TRAIN_STEPS + 10; ++t)
	{
		std::span<const float, WINDOW_SIZE> l_current_slice(&l_series[t - WINDOW_SIZE], WINDOW_SIZE);

		auto [l_query_vec, l_query_norm] = normalize_window(l_current_slice);

		l_client.top_k(WINDOW_OFFSET, std::span<const float>(l_query_vec), l_hits, l_sample_count);

		float l_weighted_sum = 0.0f;
		float l_weight_total = 0.0f;

		for (const auto& l_hit : l_hits)
		{
			outcome_record l_match{};

			const uint64_t l_index = l_hit.relative_offset / sizeof(std::array<float, WINDOW_SIZE>);

			l_client.read(TARGET_OFFSET + (l_index * sizeof(outcome_record)), std::span<uint8_t>(reinterpret_cast<uint8_t*>(&l_match), sizeof(l_match)));

			// Rescale matched outcome by query amplitude and weight by similarity^4

			float l_scale	= (l_match.window_norm > 1e-6f) ? (l_query_norm / l_match.window_norm) : 1.0f;
			float l_weight	= std::pow(std::max(0.0f, l_hit.score), 4.0f);

			l_weighted_sum += l_weight * (l_match.next_value * l_scale);
			l_weight_total += l_weight;
		}

		float l_predicted			= (l_weight_total > 0.0f) ? (l_weighted_sum / l_weight_total) : 0.0f;
		float l_actual				= l_series[t];
		float l_abs_error			= std::abs(l_actual - l_predicted);
		float l_abs_error_percent	= 0.0f;

		l_total_abs_error += l_abs_error;

		if (l_actual != 0.0)
		{
			l_abs_error_percent = (l_abs_error / l_actual) * 100.0;
		}

		l_total_abs_error_percent += l_abs_error_percent;

		std::cout << "Step " << t
					<< " | Actual: " << std::setw(7) << l_actual
					<< " | Predicted: " << std::setw(7) << l_predicted
					<< " | Abs Error: " << l_abs_error
					<< " | %: " << l_abs_error_percent
					<< "\n";
	}

	std::cout << "----------------------------------\n";
	std::cout << "total abs error: " << l_total_abs_error << "\n";
	std::cout << "total abs error percent: " << l_total_abs_error_percent << "\n";

	return 0;
}
