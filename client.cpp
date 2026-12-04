#include "glia128.h"

int main()
{
	try
	{
		glia128::client l_client;

		if (!l_client.connect("127.0.0.1", 9000))
		{
			return 1;
		}

		glia128::uint128_t l_offset = glia128::make_uint128(0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL);

		l_client.write(l_offset, "hello");

		std::array<uint8_t, 5> l_buffer{};

		l_client.read(l_offset, l_buffer);

		glia128::debug_hex(l_buffer);
		glia128::debug_string(l_buffer);
	}
	catch (const std::exception& p_exception)
	{
		std::cerr << "glia128 client error: " << p_exception.what() << "\n";

		return 1;
	}

	return 0;
}