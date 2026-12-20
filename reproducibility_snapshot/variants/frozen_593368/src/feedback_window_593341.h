#ifndef FEEDBACK_WINDOW_593341_H
#define FEEDBACK_WINDOW_593341_H
#include <cstdint>
#include <deque>
#include <vector>
#include <stdexcept>

class FeedbackWindow593341 {
public:
    struct Event { std::uint64_t tick, id; };
    std::uint64_t recorded=0, emitted=0, windows=0;
    bool active=false;
private:
    std::uint64_t width=0, start=0;
    std::deque<Event> history;
    std::vector<Event> reference;
    std::size_t cursor=0;
public:
    void configure(std::uint64_t ticks) {
        if (!ticks || active) throw std::invalid_argument("feedback window");
        width=ticks;
    }
    void record(std::uint64_t tick, std::uint64_t id) {
        if (!width || active) throw std::logic_error("record phase");
        while (!history.empty() && history.front().tick+width<tick)
            history.pop_front();
        history.push_back({tick,id});
    }
    void begin(std::uint64_t tick) {
        if (!width || active || tick<width) throw std::logic_error("begin phase");
        start=tick;reference.clear();cursor=0;
        for (const auto &e:history)
            if (e.tick>=tick-width && e.tick<tick)
                reference.push_back({e.tick-(tick-width),e.id});
        recorded+=reference.size();++windows;active=true;
    }
    template<class F> void deliver(std::uint64_t tick,F emit) {
        if (!active || tick<start || tick>=start+width)
            throw std::logic_error("delivery phase");
        const auto offset=tick-start;
        while (cursor<reference.size() && reference[cursor].tick<=offset) {
            if (reference[cursor].tick!=offset) throw std::logic_error("missed event");
            emit(reference[cursor].id);++cursor;++emitted;
        }
    }
    void end(std::uint64_t tick) {
        if (!active || tick!=start+width || cursor!=reference.size())
            throw std::logic_error("incomplete feedback window");
        active=false;reference.clear();history.clear();
    }
};
#endif
