#include "packet.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr std::size_t kDefaultPackets = 100000;
constexpr std::size_t kMaximumPackets = 10000000;

class Socket {
  public:
    Socket() : descriptor_(::socket(AF_INET, SOCK_DGRAM, 0)) {}
    ~Socket() {
        if (descriptor_ >= 0) ::close(descriptor_);
    }
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    [[nodiscard]] int get() const { return descriptor_; }
    [[nodiscard]] bool valid() const { return descriptor_ >= 0; }

  private:
    int descriptor_;
};

std::uint64_t now_ns() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

std::uint64_t percentile(const std::vector<std::uint64_t>& sorted, double fraction) {
    if (sorted.empty()) return 0;
    const auto index = static_cast<std::size_t>(fraction * static_cast<double>(sorted.size() - 1));
    return sorted[index];
}

bool parse_requested(int argc, char** argv, std::size_t& requested) {
    if (argc > 2) return false;
    if (argc == 1) {
        requested = kDefaultPackets;
        return true;
    }
    const std::string_view text(argv[1]);
    std::size_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value == 0 ||
        value > kMaximumPackets) {
        return false;
    }
    requested = value;
    return true;
}

int fail_with_errno(const char* operation) {
    std::cerr << operation << " failed: " << std::strerror(errno) << '\n';
    return 3;
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t requested = 0;
    if (!parse_requested(argc, argv, requested)) {
        std::cerr << "packet count must be an integer in [1, " << kMaximumPackets << "]\n";
        return 2;
    }

    Socket receiver;
    Socket sender;
    if (!receiver.valid() || !sender.valid()) return fail_with_errno("socket creation");

    int receive_buffer = 16 * 1024 * 1024;
    if (::setsockopt(receiver.get(), SOL_SOCKET, SO_RCVBUF, &receive_buffer,
                     sizeof(receive_buffer)) != 0) {
        return fail_with_errno("setsockopt SO_RCVBUF");
    }
    timeval timeout{0, 500000};
    if (::setsockopt(receiver.get(), SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0) {
        return fail_with_errno("setsockopt SO_RCVTIMEO");
    }

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = 0;
    if (::bind(receiver.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
        return fail_with_errno("bind");
    }
    socklen_t address_length = sizeof(address);
    if (::getsockname(receiver.get(), reinterpret_cast<sockaddr*>(&address), &address_length) != 0) {
        return fail_with_errno("getsockname");
    }

    std::vector<std::uint64_t> latencies;
    latencies.reserve(requested);
    std::uint64_t sequence_gaps = 0;
    bool receive_error = false;
    std::thread consumer([&]() {
        std::uint64_t previous = 0;
        while (latencies.size() < requested) {
            latency_lab::Packet packet{};
            const auto bytes = ::recv(receiver.get(), &packet, sizeof(packet), 0);
            if (bytes < 0) {
                if (errno != EAGAIN && errno != EWOULDBLOCK) receive_error = true;
                break;
            }
            if (bytes != static_cast<ssize_t>(sizeof(packet)) || !latency_lab::validate_packet(packet) ||
                packet.send_time_ns > now_ns()) {
                receive_error = true;
                continue;
            }
            if (previous != 0 && packet.sequence > previous + 1) {
                sequence_gaps += packet.sequence - previous - 1;
            }
            previous = packet.sequence;
            latencies.push_back(now_ns() - packet.send_time_ns);
        }
    });

    std::size_t sent_count = 0;
    bool send_error = false;
    for (std::size_t index = 0; index < requested; ++index) {
        latency_lab::Packet packet{index + 1, now_ns(), 60000.0 + static_cast<double>(index % 10),
                                   1.0};
        const auto sent = ::sendto(sender.get(), &packet, sizeof(packet), 0,
                                   reinterpret_cast<sockaddr*>(&address), sizeof(address));
        if (sent != static_cast<ssize_t>(sizeof(packet))) {
            send_error = true;
            break;
        }
        ++sent_count;
        std::this_thread::sleep_for(std::chrono::microseconds(1));
    }
    consumer.join();

    std::sort(latencies.begin(), latencies.end());
    std::cout << "{\"requested\":" << requested << ",\"sent\":" << sent_count
              << ",\"received\":" << latencies.size() << ",\"paced_interval_us\":1"
              << ",\"sequence_gaps\":" << sequence_gaps
              << ",\"p50_send_to_receive_ns\":" << percentile(latencies, 0.50)
              << ",\"p99_send_to_receive_ns\":" << percentile(latencies, 0.99) << "}\n";
    const bool complete = !send_error && !receive_error && sent_count == requested &&
                          latencies.size() == requested && sequence_gaps == 0;
    return complete ? 0 : 1;
}
