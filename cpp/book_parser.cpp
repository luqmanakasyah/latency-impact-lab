#include "packet.hpp"

#include <cmath>

namespace latency_lab {

bool validate_packet(const Packet& packet) {
    return packet.sequence > 0 && packet.send_time_ns > 0 && std::isfinite(packet.price) &&
           packet.price > 0.0 && std::isfinite(packet.quantity) && packet.quantity >= 0.0;
}

}  // namespace latency_lab
