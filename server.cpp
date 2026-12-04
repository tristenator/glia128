#include "glia128.h"

int main()
{
	try
	{
		asio::io_context io(1);

		glia128::ip_engine ip;

		if (!ip.init())
		{
			return 1;
		}

		glia128::engine engine(&ip);

		if (!engine.init())
		{
			return 1;
		}

		glia128::tcp_server tcp(io, glia128::PORT, &ip, &engine);

		io.run();
	}
	catch (const std::exception& p_exception)
	{
		std::cerr << "glia128 server error: " << p_exception.what() << "\n";

		return 1;
	}

	return 0;
}