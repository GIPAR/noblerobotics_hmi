// Gazebo bench relay. Forward measured contact changes immediately and cap
// repeated reports of the same collision pairs. No timer replays old contact.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <utility>

#include <gz/msgs/contacts.pb.h>
#include <gz/transport/Node.hh>

namespace {
using Contacts = gz::msgs::Contacts;
using Clock = std::chrono::steady_clock;
using Pairs = std::set<std::pair<uint64_t, uint64_t>>;

class ContactGate {
 public:
  bool take(const Contacts &message, Clock::time_point now) {
    Pairs observed;
    for (const auto &contact : message.contact()) {
      const auto first = contact.collision1().id();
      const auto second = contact.collision2().id();
      observed.emplace(std::min(first, second), std::max(first, second));
    }
    if (last_sent && observed == previous && now - *last_sent < std::chrono::milliseconds(20)) {
      return false;
    }
    last_sent = now;
    previous = std::move(observed);
    return true;
  }

 private:
  std::optional<Clock::time_point> last_sent;
  Pairs previous;
};

bool check_gate() {
  using namespace std::chrono_literals;
  ContactGate gate;
  Contacts holding;
  auto *pair = holding.add_contact();
  pair->mutable_collision1()->set_id(1);
  pair->mutable_collision2()->set_id(2);
  Contacts empty;
  const auto start = Clock::time_point{};
  if (!gate.take(holding, start)) return false;
  for (int step = 1; step < 20; ++step) {
    if (gate.take(holding, start + std::chrono::milliseconds(step))) return false;
  }
  return gate.take(holding, start + 20ms)
      && gate.take(empty, start + 21ms)
      && gate.take(holding, start + 22ms)
      && !gate.take(holding, start + 23ms)
      && gate.take(holding, start + 42ms);
}
}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--self-test") {
    return check_gate() ? 0 : 1;
  }
  if (argc != 2) {
    std::cerr << "Usage: grip_contact_relay <arm-topic-prefix>\n";
    return 2;
  }
  const std::string prefix = argv[1];
  ContactGate front_gate, back_gate;
  gz::transport::Node node;
  auto subscribe = [&](const std::string &finger, ContactGate &gate) {
    const auto original = prefix + "/" + finger + "_finger/contact";
    auto publisher = node.Advertise<Contacts>(original + "/sampled");
    auto callback = [publisher, &gate](const Contacts &message) mutable {
      if (gate.take(message, Clock::now())) publisher.Publish(message);
    };
    return publisher && node.Subscribe<Contacts>(original, callback);
  };
  if (!subscribe("front", front_gate) || !subscribe("back", back_gate)) {
    std::cerr << "Could not initialise the two contact topics\n";
    return 1;
  }
  gz::transport::waitForShutdown();
}
