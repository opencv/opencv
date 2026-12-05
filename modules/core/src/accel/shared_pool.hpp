// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#ifndef OPENCV_CORE_ACCEL_SHARED_POOL_HPP
#define OPENCV_CORE_ACCEL_SHARED_POOL_HPP

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <list>
#include <map>
#include <vector>

namespace cv { namespace accel { namespace detail {

// The caller holds its device's pool mutex. Released pointers are freed outside that mutex.
class SharedPool
{
    struct Block;
    typedef std::list<Block> Order;
    typedef std::multimap<size_t, Order::iterator> Sizes;
    struct Block { void* pointer; Sizes::iterator bySize; };
public:
    SharedPool() = default;
    SharedPool(const SharedPool&) = delete;
    SharedPool& operator=(const SharedPool&) = delete;
    void allocated(void* pointer, size_t capacity) { inUse_[pointer] = capacity; }
    bool take(size_t size, void** pointer)
    {
        auto best = sizes_.lower_bound(size);
        if (best == sizes_.end() || best->first - size >= std::max((size_t)4096, size / 8)) return false;
        *pointer = best->second->pointer;
        inUse_[*pointer] = best->first;
        bytes_ -= best->first;
        order_.erase(best->second);
        sizes_.erase(best);
        return true;
    }
    void release(void* pointer, size_t limit, std::vector<void*>& freed)
    {
        auto used = inUse_.find(pointer);
        if (used != inUse_.end())
        {
            if (used->second <= limit)
            {
                order_.push_back(Block());
                auto block = std::prev(order_.end());
                block->pointer = pointer;
                block->bySize = sizes_.insert(std::make_pair(used->second, block));
                bytes_ += used->second;
                pointer = 0;
            }
            inUse_.erase(used);
        }
        if (pointer) freed.push_back(pointer);
        trim(limit, freed);
    }
    void trim(size_t limit, std::vector<void*>& freed)
    {
        while (bytes_ > limit)
        {
            auto oldest = order_.begin();
            freed.push_back(oldest->pointer);
            bytes_ -= oldest->bySize->first;
            sizes_.erase(oldest->bySize); // erase by iterator, no search or scan
            order_.erase(oldest);
        }
    }
    size_t reservedBytes() const { return bytes_; }
private:
    std::map<void*, size_t> inUse_;
    Order order_;
    Sizes sizes_;
    size_t bytes_ = 0;
};

}}}
#endif
