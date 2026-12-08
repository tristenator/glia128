#ifndef GLIA128_CLIENT_H
#define GLIA128_CLIENT_H

class client
{
	public:

	client() : io(1), socket(this->io), maximum_payload(0), maximum_compute_bytes(0), maximum_ms(0), page_size(0)
	{
		::signal(SIGPIPE, SIG_IGN);
	}

	bool connect(std::string p_host, uint16_t p_port)
	{
		asio::error_code l_error_code;

		this->socket.close(l_error_code);

		tcp::resolver l_resolver(this->io);

		auto l_endpoints = l_resolver.resolve(p_host, std::to_string(p_port), l_error_code);

		if (l_error_code)
		{
			return false;
		}

		asio::connect(this->socket, l_endpoints, l_error_code);

		if (l_error_code)
		{
			std::cerr << "glia128::client::connect: could not connect\n";

			return false;
		}

		{
			asio::error_code l_nodelay_error_code;

			this->socket.set_option(tcp::no_delay(true), l_nodelay_error_code);
		}

		if (!this->send_server_info())
		{
			return false;
		}

		return true;
	}

	size_t write(uint128_t p_offset, const std::string_view p_payload)
	{
		std::span<const uint8_t> l_payload(reinterpret_cast<const uint8_t*>(p_payload.data()), p_payload.size());

		size_t r_bytes_written = this->write(p_offset, l_payload);

		return r_bytes_written;
	}

	size_t write(uint128_t p_offset, std::span<const uint8_t> p_payload)
	{
		if (this->maximum_payload == 0)
		{
			std::cerr << "glia128::client::write: this->maximum_payload is zero\n";

			return 0;
		}

		if (p_payload.size() == 0)
		{
			std::cerr << "glia128::client::write: p_payload.size() is zero\n";

			return 0;
		}

		size_t r_total_written	= 0;
		size_t l_remaining		= p_payload.size();

		while (l_remaining > 0)
		{
			size_t l_length = l_remaining;

			if (l_length > this->maximum_payload)
			{
				l_length = this->maximum_payload;
			}

			std::span<const uint8_t> l_payload_buffer = p_payload.subspan(r_total_written, l_length);

			glia128::client_write_result l_result = this->low_level_write(p_offset, l_payload_buffer);

			if (l_result.wait_ms)
			{
				glia128::sleep_milliseconds(l_result.wait_ms);
			}

			if (!l_result.status)
			{
				std::cerr << "glia128::client::write: could not write payload\n";

				return r_total_written;
			}

			r_total_written		+= l_result.bytes_written;
			p_offset			+= l_result.bytes_written;
			l_remaining			-= l_result.bytes_written;
		}

		return r_total_written;
	}

	size_t write(uint128_t p_offset, std::span<const float> p_payload)
	{
		std::span<const uint8_t> l_bytes(reinterpret_cast<const uint8_t*>(p_payload.data()), p_payload.size_bytes());

		return this->write(p_offset, l_bytes);
	}

	size_t write(uint128_t p_offset, std::span<const float16_t> p_payload)
	{
		std::span<const uint8_t> l_bytes(reinterpret_cast<const uint8_t*>(p_payload.data()), p_payload.size_bytes());

		return this->write(p_offset, l_bytes);
	}

	size_t write(uint128_t p_offset, std::span<const int8_t> p_payload)
	{
		std::span<const uint8_t> l_bytes(reinterpret_cast<const uint8_t*>(p_payload.data()), p_payload.size_bytes());

		return this->write(p_offset, l_bytes);
	}

	size_t read(uint128_t p_offset, std::span<uint8_t> p_buffer)
	{
		if (this->maximum_payload == 0 || p_buffer.empty())
		{
			std::cerr << "glia128::client::read: maximum_payload is zero or buffer is empty\n";

			return 0;
		}

		size_t r_total_read	= 0;
		size_t l_remaining	= p_buffer.size();

		while (l_remaining > 0)
		{
			size_t l_length = std::min<size_t>(l_remaining, this->maximum_payload);

			std::span<uint8_t> l_slice = p_buffer.subspan(r_total_read, l_length);

			if (!this->low_level_read(p_offset, l_slice))
			{
				std::cerr << "glia128::client::read: could not read payload\n";

				return r_total_read;
			}

			r_total_read += l_length;
			p_offset     += l_length;
			l_remaining  -= l_length;
		}

		return r_total_read;
	}

	size_t dot_batch(uint128_t p_offset,
						std::span<const float> p_query,
						std::span<float> p_scores)
	{
		if (p_query.empty() || p_scores.empty() || p_query.size_bytes() > this->maximum_payload)
		{
			return 0;
		}

		const uint32_t l_maximum_batch_count = this->get_maximum_dot_batch_count(p_query.size_bytes());

		if (l_maximum_batch_count == 0)
		{
			return 0;
		}

		size_t r_total_scored	= 0;
		size_t l_remaining		= p_scores.size();

		while (l_remaining > 0)
		{
			size_t l_length = std::min<size_t>(l_remaining, l_maximum_batch_count);

			std::span<float> l_scores_slice = p_scores.subspan(r_total_scored, l_length);

			glia128::client_compute_result l_result = this->low_level_dot_batch(glia128::OPERATION_DOT_BATCH_F32,
																					p_offset,
																					std::as_bytes(p_query),
																					l_scores_slice);

			if (l_result.wait_ms)
			{
				glia128::sleep_milliseconds(l_result.wait_ms);
			}

			if (!l_result.status)
			{
				std::cerr << "glia128::client::dot_batch(float): could not dot batch\n";

				return r_total_scored;
			}

			const size_t l_scored = l_result.bytes_written / sizeof(float);

			r_total_scored	+= l_scored;
			p_offset		+= (static_cast<uint128_t>(l_scored) * p_query.size_bytes());

			l_remaining -= l_scored;
		}

		return r_total_scored;
	}

	size_t dot_batch(uint128_t p_offset,
						std::span<const float16_t> p_query,
						std::span<float> p_scores)
	{
		if (p_query.empty() || p_scores.empty() || p_query.size_bytes() > this->maximum_payload)
		{
			return 0;
		}

		const uint32_t l_maximum_batch_count = this->get_maximum_dot_batch_count(p_query.size_bytes());

		if (l_maximum_batch_count == 0)
		{
			return 0;
		}

		size_t r_total_scored	= 0;
		size_t l_remaining		= p_scores.size();

		while (l_remaining > 0)
		{
			size_t l_length = std::min<size_t>(l_remaining, l_maximum_batch_count);

			std::span<float> l_scores_slice = p_scores.subspan(r_total_scored, l_length);

			glia128::client_compute_result l_result = this->low_level_dot_batch(glia128::OPERATION_DOT_BATCH_F16,
																					p_offset,
																					std::as_bytes(p_query),
																					l_scores_slice);

			if (l_result.wait_ms)
			{
				glia128::sleep_milliseconds(l_result.wait_ms);
			}

			if (!l_result.status)
			{
				std::cerr << "glia128::client::dot_batch(float16_t): could not dot batch\n";

				return r_total_scored;
			}

			const size_t l_scored = l_result.bytes_written / sizeof(float);

			r_total_scored	+= l_scored;
			p_offset		+= (static_cast<uint128_t>(l_scored) * p_query.size_bytes());

			l_remaining -= l_scored;
		}

		return r_total_scored;
	}

	size_t dot_batch(uint128_t p_offset,
						std::span<const int8_t> p_query,
						std::span<float> p_scores)
	{
		if (p_query.empty() || p_scores.empty() || p_query.size_bytes() > this->maximum_payload)
		{
			return 0;
		}

		const uint32_t l_maximum_batch_count = this->get_maximum_dot_batch_count(p_query.size_bytes());

		if (l_maximum_batch_count == 0)
		{
			return 0;
		}

		size_t r_total_scored	= 0;
		size_t l_remaining		= p_scores.size();

		while (l_remaining > 0)
		{
			size_t l_length = std::min<size_t>(l_remaining, l_maximum_batch_count);

			std::span<float> l_scores_slice = p_scores.subspan(r_total_scored, l_length);

			glia128::client_compute_result l_result = this->low_level_dot_batch(glia128::OPERATION_DOT_BATCH_I8,
																					p_offset,
																					std::as_bytes(p_query),
																					l_scores_slice);

			if (l_result.wait_ms)
			{
				glia128::sleep_milliseconds(l_result.wait_ms);
			}

			if (!l_result.status)
			{
				std::cerr << "glia128::client::dot_batch(int8_t): could not dot batch\n";

				return r_total_scored;
			}

			const size_t l_scored = l_result.bytes_written / sizeof(float);

			r_total_scored	+= l_scored;
			p_offset		+= (static_cast<uint128_t>(l_scored) * p_query.size_bytes());

			l_remaining -= l_scored;
		}

		return r_total_scored;
	}

	template <typename T>
	size_t top_k(uint128_t p_offset,
				 std::span<const T> p_query,
				 std::span<glia128::top_k_entry> p_results,
				 uint64_t p_total_candidates)
	{
		static_assert(std::is_same_v<T, float> || std::is_same_v<T, float16_t> || std::is_same_v<T, int8_t>, "glia128::client::top_k supports float, float16_t, and int8_t only");

		const uint64_t l_k = p_results.size();
		const uint64_t l_n = p_total_candidates;

		if (p_query.empty() || l_k == 0)
		{
			return 0;
		}

		const uint64_t l_bytes_per_vector = p_query.size() * sizeof(T);

		if (l_bytes_per_vector > this->maximum_payload || l_bytes_per_vector > this->maximum_compute_bytes)
		{
			return 0;
		}

		const uint64_t l_k_bytes = p_results.size() * sizeof(float);

		if (l_k_bytes > this->maximum_payload || l_k_bytes > this->maximum_compute_bytes)
		{
			return 0;
		}

		const uint64_t l_maximum_n_per_batch = std::min<uint64_t>(65535, this->maximum_compute_bytes / l_bytes_per_vector);

		if (l_maximum_n_per_batch == 0)
		{
			return 0;
		}

		size_t l_k_count = 0;

		std::vector<glia128::top_k_entry> l_k_results(static_cast<size_t>(l_k));

		uint64_t l_remaining_n		= l_n;
		uint64_t l_relative_offset	= 0;

		while (l_remaining_n > 0)
		{
			uint16_t l_batch_n = static_cast<uint16_t>(std::min<uint64_t>(l_remaining_n, l_maximum_n_per_batch));

			std::span<glia128::top_k_entry> l_k_span(l_k_results.data(), l_k);

			while (true)
			{
				glia128::client_compute_result l_result = this->low_level_top_k(p_offset, p_query, l_k_span, l_batch_n);

				if (l_result.wait_ms)
				{
					glia128::sleep_milliseconds(l_result.wait_ms);
				}

				if (!l_result.status)
				{
					std::cerr << "glia128::client::top_k: could not compute top_k\n";

					return 0;
				}

				if (l_result.bytes_written == 0)
				{
					continue;
				}

				break;
			}

			for (size_t i = 0; i < l_k; ++i)
			{
				glia128::top_k_entry& l_k_candidate = l_k_span[i];

				l_k_candidate.relative_offset	+= l_relative_offset;
				l_k_candidate.index				= l_k_candidate.relative_offset / l_bytes_per_vector;

				if (l_k_count < l_k)
				{
					p_results[l_k_count] = l_k_candidate;

					++l_k_count;

					std::ranges::sort(p_results.first(l_k_count), std::greater{}, &glia128::top_k_entry::score);
				}
				else if (l_k_candidate.score > p_results[l_k - 1].score)
				{
					p_results[l_k - 1] = l_k_candidate;

					std::ranges::sort(p_results, std::greater{}, &glia128::top_k_entry::score);
				}
			}

			l_remaining_n -= l_batch_n;

			l_relative_offset	+= (static_cast<uint64_t>(l_batch_n) * l_bytes_per_vector);
			p_offset			+= (static_cast<uint64_t>(l_batch_n) * l_bytes_per_vector);
		}

		return static_cast<size_t>(l_k);
	}

	template <typename T>
	size_t softmax(uint128_t p_offset,
					std::span<const T> p_query,
					std::span<float> p_scores)
	{
		size_t r_rows = this->dot_batch(p_offset, p_query, p_scores);

		if (r_rows > 0)
		{
			glia128::softmax(p_scores.first(r_rows));
		}

		return r_rows;
	}

	template <typename T>
	size_t gemv(uint128_t p_weights_offset,
				std::span<const T> p_input,
				std::span<const float> p_bias,
				std::span<float> p_output)
	{
		if (!p_bias.empty() && p_bias.size() != p_output.size())
		{
			return 0;
		}

		const size_t r_rows = this->dot_batch(p_weights_offset, p_input, p_output);

		if (!p_bias.empty())
		{
			for (size_t i = 0; i < r_rows; ++i)
			{
				p_output[i] += p_bias[i];
			}
		}

		return r_rows;
	}

	template <size_t t_digest_bytes>
	size_t hash_blake3(uint128_t p_offset,
							uint64_t p_length_in_bytes,
							std::span<uint8_t> p_result)
	{
		static_assert(t_digest_bytes == 16 || t_digest_bytes == 32, "glia128::client::hash_blake3 can only be t_digest_bytes of 16 or 32");

		std::fill(p_result.begin(), p_result.end(), 0x00);

		if (p_length_in_bytes == 0)
		{
			return 0;
		}

		if (p_length_in_bytes > this->maximum_compute_bytes)
		{
			return 0;
		}

		if (p_result.size() != t_digest_bytes)
		{
			return 0;
		}

		while (true)
		{
			glia128::client_compute_result l_result = this->low_level_hash_blake3<t_digest_bytes>(p_offset,
																									p_length_in_bytes,
																									p_result);

			if (l_result.wait_ms)
			{
				glia128::sleep_milliseconds(l_result.wait_ms);
			}

			if (!l_result.status)
			{
				std::cerr << "glia128::client::hash_blake3_128: could not hash\n";

				return 0;
			}

			if (l_result.bytes_written == 0)
			{
				continue;
			}

			return l_result.bytes_written;
		}
	}

	uint64_t get_page_size() const noexcept
	{
		return this->page_size;
	}

	private:

	asio::io_context io;

	asio::ip::tcp::socket socket;

	uint32_t maximum_payload;
	uint32_t maximum_compute_bytes;
	uint32_t maximum_ms;

	uint64_t page_size;

	std::array<uint8_t, glia128::HEADER_SIZE> header{};

	uint32_t get_maximum_dot_batch_count(size_t p_query_bytes) const noexcept
	{
		if (p_query_bytes == 0 || this->maximum_compute_bytes == 0 || this->maximum_payload < sizeof(float))
		{
			return 0;
		}

		uint64_t l_maximum_by_compute	= this->maximum_compute_bytes / p_query_bytes;
		uint64_t l_maximum_by_response	= this->maximum_payload / sizeof(float);

		uint64_t r_maximum = std::min(l_maximum_by_compute, l_maximum_by_response);

		return static_cast<uint32_t>(std::min<uint64_t>(r_maximum, std::numeric_limits<uint32_t>::max()));
	}

	bool send_server_info()
	{
		asio::error_code l_error_code;

		std::array<uint8_t, glia128::HEADER_SIZE> l_header{};

		glia128::pack_header(l_header, glia128::OPERATION_SERVER_INFO, 0, 0, 0);

		asio::write(this->socket, asio::buffer(l_header), l_error_code);

		if (l_error_code)
		{
			std::cerr << "glia128::client::send_server_info: could not write\n";

			return false;
		}

		std::array<uint8_t, glia128::MAXIMUM_RESPONSE_SIZE> l_response{};

		asio::read(this->socket, asio::buffer(l_response), l_error_code);

		if (l_error_code)
		{
			std::cerr << "glia128::client::send_server_info: could not read\n";

			return false;
		}

		this->maximum_payload		= glia128::parse_uint32(&l_response[0]);
		this->maximum_compute_bytes	= glia128::parse_uint64(&l_response[4]);
		this->page_size				= glia128::parse_uint64(&l_response[12]);
		this->maximum_ms			= glia128::parse_uint32(&l_response[20]);

		return true;
	}

	glia128::client_write_result low_level_write(uint128_t p_offset, std::span<const uint8_t> p_buffer)
	{
		glia128::pack_header(this->header, glia128::OPERATION_WRITE, p_offset, static_cast<uint32_t>(p_buffer.size()), 0);

		std::array<asio::const_buffer, 2> l_buffers =
		{
			asio::buffer(this->header),
			asio::buffer(p_buffer.data(), p_buffer.size())
		};

		asio::error_code l_error_code;

		asio::write(this->socket, l_buffers, l_error_code);

		if (l_error_code)
		{
			return glia128::client_write_result{0, 0, false};
		}

		std::array<uint8_t, glia128::RESPONSE_SIZE> l_response{};

		asio::read(this->socket, asio::buffer(l_response), l_error_code);

		if (l_error_code)
		{
			return glia128::client_write_result{0, 0, false};
		}

		uint32_t l_bytes_written	= glia128::parse_uint32(&l_response[0]);
		uint32_t l_wait_ms			= glia128::parse_uint32(&l_response[4]);

		glia128::client_write_result r_write_result{l_bytes_written, l_wait_ms, true};

		return r_write_result;
	}

	bool low_level_read(uint128_t p_offset, std::span<uint8_t> p_buffer)
	{
		if (p_buffer.size() == 0)
		{
			return false;
		}

		glia128::pack_header(this->header, glia128::OPERATION_READ, p_offset, static_cast<uint32_t>(p_buffer.size()), 0);

		asio::error_code l_error_code;

		asio::write(this->socket, asio::buffer(this->header), l_error_code);

		if (l_error_code)
		{
			return false;
		}

		asio::read(this->socket, asio::buffer(p_buffer), l_error_code);

		if (l_error_code)
		{
			return false;
		}
		else
		{
			return true;
		}
	}

	glia128::client_compute_result low_level_dot_batch(uint8_t p_operation, uint128_t p_offset, std::span<const std::byte> p_query, std::span<float> p_scores)
	{
		if (p_operation != glia128::OPERATION_DOT_BATCH_F32 &&
			p_operation != glia128::OPERATION_DOT_BATCH_F16 &&
			p_operation != glia128::OPERATION_DOT_BATCH_I8)
		{
			return glia128::client_compute_result{0, 0, false};
		}

		glia128::pack_header(this->header, p_operation, p_offset, static_cast<uint32_t>(p_query.size()), static_cast<uint32_t>(p_scores.size()));

		std::array<asio::const_buffer, 2> l_buffers =
		{
			asio::buffer(this->header),
			asio::buffer(p_query.data(), p_query.size())
		};

		asio::error_code l_error_code;

		asio::write(this->socket, l_buffers, l_error_code);

		if (l_error_code)
		{
			return glia128::client_compute_result{0, 0, false};
		}

		std::array<uint8_t, glia128::RESPONSE_SIZE> l_response{};

		asio::read(this->socket, asio::buffer(l_response), l_error_code);

		if (l_error_code)
		{
			asio::error_code l_close_error_code;

			this->socket.close(l_close_error_code);

			return glia128::client_compute_result{0, 0, false};
		}

		uint32_t l_bytes_written	= glia128::parse_uint32(&l_response[0]);
		uint32_t l_wait_ms			= glia128::parse_uint32(&l_response[4]);

		if (l_bytes_written == 0)
		{
			return glia128::client_compute_result{0, l_wait_ms, (l_wait_ms != 0)};
		}

		if (l_bytes_written != p_scores.size_bytes())
		{
			asio::error_code l_close_error_code;

			this->socket.close(l_close_error_code);

			return glia128::client_compute_result{0, 0, false};
		}

		asio::read(this->socket, asio::buffer(p_scores.data(), p_scores.size_bytes()), l_error_code);

		if (l_error_code)
		{
			return glia128::client_compute_result{0, l_wait_ms, false};
		}

		return glia128::client_compute_result{l_bytes_written, l_wait_ms, true};
	}

	template <typename T>
	glia128::client_compute_result low_level_top_k(uint128_t p_offset, std::span<const T> p_query, std::span<glia128::top_k_entry> p_top_k_entries, uint16_t p_batch_n)
	{
		static_assert(std::is_same_v<T, float> || std::is_same_v<T, float16_t> || std::is_same_v<T, int8_t>, "glia128_client::low_level_top_k: supports float, float16_t, and int8_t only");
		static_assert(sizeof(glia128::top_k_entry) >= glia128::TOP_K_ENTRY_WIRE_SIZE, "glia128_client::low_level_top_k: glia128::top_k_entry must be >= glia128::TOP_K_ENTRY_WIRE_SIZE");

		uint8_t l_operation = 0;

		if constexpr (std::is_same_v<T, float>)
		{
			l_operation = glia128::OPERATION_TOP_K_F32;
		}
		else if constexpr (std::is_same_v<T, glia128::float16_t>)
		{
			l_operation = glia128::OPERATION_TOP_K_F16;
		}
		else if constexpr (std::is_same_v<T, int8_t>)
		{
			l_operation = glia128::OPERATION_TOP_K_I8;
		}

		glia128::pack_top_k_header(this->header, l_operation, p_offset, static_cast<uint32_t>(p_query.size_bytes()), static_cast<uint16_t>(p_top_k_entries.size()), static_cast<uint16_t>(p_batch_n));

		std::array<asio::const_buffer, 2> l_buffers =
		{
			asio::buffer(this->header),
			asio::buffer(p_query.data(), p_query.size_bytes())
		};

		asio::error_code l_error_code;

		asio::write(this->socket, l_buffers, l_error_code);

		if (l_error_code)
		{
			return glia128::client_compute_result{0, 0, false};
		}

		std::array<uint8_t, glia128::RESPONSE_SIZE> l_response{};

		asio::read(this->socket, asio::buffer(l_response), l_error_code);

		if (l_error_code)
		{
			asio::error_code l_close_error_code;

			this->socket.close(l_close_error_code);

			return glia128::client_compute_result{0, 0, false};
		}

		uint32_t l_bytes_written	= glia128::parse_uint32(&l_response[0]);
		uint32_t l_wait_ms			= glia128::parse_uint32(&l_response[4]);

		if (l_bytes_written == 0)
		{
			return glia128::client_compute_result{0, l_wait_ms, (l_wait_ms != 0)};
		}

		if (l_bytes_written != p_top_k_entries.size() * glia128::TOP_K_ENTRY_WIRE_SIZE)
		{
			asio::error_code l_close_error_code;

			this->socket.close(l_close_error_code);

			return glia128::client_compute_result{0, 0, false};
		}

		uint8_t* l_raw = std::start_lifetime_as_array<uint8_t>(p_top_k_entries.data(), p_top_k_entries.size_bytes());

		asio::read(this->socket, asio::buffer(l_raw, static_cast<size_t>(l_bytes_written)), l_error_code);

		if (l_error_code)
		{
			asio::error_code l_close_error_code;

			this->socket.close(l_close_error_code);

			return glia128::client_compute_result{0, l_wait_ms, false};
		}

		for (size_t i = p_top_k_entries.size(); i > 0; --i)
		{
			const uint8_t* l_source = l_raw + ((i - 1) * glia128::TOP_K_ENTRY_WIRE_SIZE);

			uint64_t l_relative_offset	= glia128::load_little_endian<uint64_t>(l_source + 0);
			float l_score				= glia128::load_little_endian<float>(l_source + 8);

			std::construct_at(&p_top_k_entries[i - 1], glia128::top_k_entry{l_relative_offset, 0, l_score});
		}

		return glia128::client_compute_result{l_bytes_written, l_wait_ms, true};
	}

	template <size_t t_digest_bytes>
	glia128::client_compute_result low_level_hash_blake3(uint128_t p_offset,
															uint64_t p_length_in_bytes,
															std::span<uint8_t> p_result)
	{
		static_assert(t_digest_bytes == 16 || t_digest_bytes == 32, "glia128::client::low_level_hash_blake3 can only be t_digest_bytes of 16 or 32");

		uint8_t l_operation = glia128::OPERATION_HASH_BLAKE3_128;

		if constexpr (t_digest_bytes == 32)
		{
			l_operation = glia128::OPERATION_HASH_BLAKE3_256;
		}

		if (p_result.size() != t_digest_bytes)
		{
			return glia128::client_compute_result{0, 0, false};
		}

		glia128::pack_hash_blake3_header(this->header, l_operation, p_offset, p_length_in_bytes);

		asio::error_code l_error_code;

		asio::write(this->socket, asio::buffer(this->header), l_error_code);

		if (l_error_code)
		{
			asio::error_code l_close_error_code;

			this->socket.close(l_close_error_code);

			return glia128::client_compute_result{0, 0, false};
		}

		std::array<uint8_t, glia128::RESPONSE_SIZE> l_response{};

		asio::read(this->socket, asio::buffer(l_response), l_error_code);

		if (l_error_code)
		{
			asio::error_code l_close_error_code;

			this->socket.close(l_close_error_code);

			return glia128::client_compute_result{0, 0, false};
		}

		uint32_t l_bytes_written	= glia128::parse_uint32(&l_response[0]);
		uint32_t l_wait_ms			= glia128::parse_uint32(&l_response[4]);

		if (l_bytes_written == 0)
		{
			return glia128::client_compute_result{0, l_wait_ms, (l_wait_ms != 0)};
		}

		if (l_bytes_written != p_result.size())
		{
			asio::error_code l_close_error_code;

			this->socket.close(l_close_error_code);

			return glia128::client_compute_result{0, 0, false};
		}

		asio::read(this->socket, asio::buffer(p_result.data(), p_result.size()), l_error_code);

		if (l_error_code)
		{
			asio::error_code l_close_error_code;

			this->socket.close(l_close_error_code);

			return glia128::client_compute_result{0, 0, false};
		}

		return glia128::client_compute_result{l_bytes_written, l_wait_ms, true};
	}
};

#endif