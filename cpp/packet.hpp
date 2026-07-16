#pragma once

#include <cstdint>

namespace latency_lab {

struct Packet {
    std::uint64_t sequence;
    std::uint64_t send_time_ns;
    double price;
    double quantity;
};

bool validate_packet(const Packet& packet);

}  // namespace latency_lab
