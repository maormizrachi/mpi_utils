#ifndef MPI_UTILS_MPI_ALLTOALL_HPP
#define MPI_UTILS_MPI_ALLTOALL_HPP

#include <cassert>
#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <mpi.h>
#include <boost/container/flat_map.hpp>
#include "serialize/Serializer.hpp"
#include "MPI_complex_dtype.hpp"
#include "MpiUtilsError.hpp"
#include "mpi_exchange.hpp"

#define MPI_EXCHANGE_ALLTOALL_TAG 1039
#ifndef MPI_EXCHANGE_SPARSE_TAG
#define MPI_EXCHANGE_SPARSE_TAG 1040
#endif
#ifndef MPI_IEXCHANGE_SPARSE_TAG
#define MPI_IEXCHANGE_SPARSE_TAG MPI_EXCHANGE_SPARSE_TAG
#endif
#define MPI_FLAT_SPARSE_COUNT_TAG 1042
#define MPI_FLAT_SPARSE_DATA_TAG 1043

// ============================================================================
// Serializer memory management (static buffer release policy)
// ============================================================================

namespace mpi_utils_detail {

constexpr size_t SERIALIZER_SOFT_RELEASE_BYTES = 32ull * 1024ull * 1024ull;
constexpr size_t SERIALIZER_HARD_RELEASE_BYTES = 128ull * 1024ull * 1024ull;
constexpr size_t SERIALIZER_WASTE_FACTOR = 4;

inline bool should_release_serializer(const Serializer &s)
{
    size_t cap = s.capacity();
    size_t live = s.size();
    if(cap >= SERIALIZER_HARD_RELEASE_BYTES)
    {
        return true;
    }
    if(cap >= SERIALIZER_SOFT_RELEASE_BYTES && cap > SERIALIZER_WASTE_FACTOR * std::max<size_t>(live, 1))
    {
        return true;
    }
    return false;
}

inline void release_oversized_serializers(std::vector<Serializer> &bufs)
{
    for(Serializer &s : bufs)
    {
        if(should_release_serializer(s))
        {
            s.release();
        }
    }
}

} // namespace mpi_utils_detail

// ============================================================================
// Internal helpers
// ============================================================================

inline int MPI_serialize_count_to_int(const size_t count, const std::string &context)
{
    if(count > static_cast<size_t>(std::numeric_limits<int>::max()))
    {
        MpiUtilsError eo(context + ": message is too large for MPI int counts");
        eo.addEntry("Count", count);
        eo.addEntry("Max int", std::numeric_limits<int>::max());
        throw eo;
    }
    return static_cast<int>(count);
}

template<typename ContainerType>
class MPI_container_has_data
{
    template<typename C>
    static auto test(int) -> decltype(std::declval<const C&>().data(), std::true_type{});

    template<typename>
    static std::false_type test(...);

public:
    static constexpr bool value = decltype(test<ContainerType>(0))::value;
};

template<typename T, typename ContainerType>
inline size_t MPI_insert_sparse_payload(Serializer &send, const ContainerType &values)
{
    if constexpr(!is_serializable<T>::value &&
                 std::is_trivially_copyable_v<T> &&
                 !std::is_same_v<T, bool> &&
                 MPI_container_has_data<ContainerType>::value)
    {
        const size_t count = values.size();
        if(count > std::numeric_limits<size_t>::max() / sizeof(T))
        {
            MpiUtilsError eo("MPI_insert_sparse_payload: byte count overflow");
            eo.addEntry("Element count", count);
            eo.addEntry("Element size", sizeof(T));
            throw eo;
        }

        const size_t bytes = count * sizeof(T);
        if(bytes > 0)
        {
            std::memcpy(send.resize(bytes), values.data(), bytes);
        }
        return bytes;
    }
    else
    {
        return send.insert_all(values);
    }
}

template<typename T>
inline size_t MPI_extract_sparse_payload(const Serializer &recv,
                                         std::vector<T> &values,
                                         const size_t offset,
                                         const size_t bytes)
{
    if constexpr(!is_serializable<T>::value &&
                 std::is_trivially_copyable_v<T> &&
                 !std::is_same_v<T, bool>)
    {
        if(bytes % sizeof(T) != 0)
        {
            MpiUtilsError eo("MPI_extract_sparse_payload: payload is not a whole number of elements");
            eo.addEntry("Bytes", bytes);
            eo.addEntry("Element size", sizeof(T));
            throw eo;
        }

        values.resize(bytes / sizeof(T));
        if(bytes > 0)
        {
            std::memcpy(values.data(), recv.getData() + offset, bytes);
        }
        return bytes;
    }
    else
    {
        return recv.extract(values, offset, bytes);
    }
}

// ============================================================================
// Sparse all-to-all
// ============================================================================

template<typename T, template<typename...> class Container, typename... Ts>
std::vector<std::pair<rank_t, std::vector<T>>> MPI_Exchange_sparse_by_rank(const std::vector<Container<T, Ts...>> &data,
                                                                           const MPI_Comm &comm,
                                                                           const int tag = MPI_EXCHANGE_SPARSE_TAG)
{
    rank_t size;
    MPI_Comm_size(comm, &size);
    if(static_cast<rank_t>(data.size()) != size)
    {
        MpiUtilsError eo("MPI_Exchange_sparse_by_rank: data size must match communicator size");
        eo.addEntry("Data size", data.size());
        eo.addEntry("Comm size", size);
        throw eo;
    }

    using ContainerType = Container<T, Ts...>;

    static constexpr size_t MPI_SPARSE_CHUNK = static_cast<size_t>(std::numeric_limits<int>::max());

    if constexpr(MPI_has_complex_dtype<T>::value && MPI_container_has_data<ContainerType>::value)
    {
        MPI_Datatype dtype = MPI_has_complex_dtype<T>::getDatatype();
        std::vector<size_t> sendCounts(size, 0);
        std::vector<rank_t> outgoingRanks;

        for(rank_t _rank = 0; _rank < size; _rank++)
        {
            sendCounts[_rank] = data[_rank].size();
            if(sendCounts[_rank] > 0)
            {
                outgoingRanks.push_back(_rank);
            }
        }

        std::vector<size_t> recvCounts(size, 0);
        {
            std::vector<long long> sendLL(size), recvLL(size);
            for(rank_t r = 0; r < size; r++)
            {
                sendLL[r] = static_cast<long long>(sendCounts[r]);
            }
            MPI_Alltoall(sendLL.data(), 1, MPI_LONG_LONG, recvLL.data(), 1, MPI_LONG_LONG, comm);
            for(rank_t r = 0; r < size; r++)
            {
                recvCounts[r] = static_cast<size_t>(recvLL[r]);
            }
        }

        std::vector<rank_t> incomingRanks;
        for(rank_t _rank = 0; _rank < size; _rank++)
        {
            if(recvCounts[_rank] > 0)
            {
                incomingRanks.push_back(_rank);
            }
        }

        rank_t myRank;
        MPI_Comm_rank(comm, &myRank);

        std::vector<std::pair<rank_t, std::vector<T>>> result;
        result.reserve(incomingRanks.size());
        for(rank_t _rank : incomingRanks)
        {
            result.emplace_back(_rank, std::vector<T>(recvCounts[_rank]));
        }

        std::vector<MPI_Request> requests;
        requests.reserve(incomingRanks.size() + outgoingRanks.size());

        for(size_t i = 0; i < incomingRanks.size(); ++i)
        {
            const rank_t recvFrom = incomingRanks[i];
            const size_t rCnt = recvCounts[recvFrom];
            if(recvFrom == myRank)
            {
                std::memcpy(result[i].second.data(),
                            data[myRank].data(),
                            rCnt * sizeof(T));
                continue;
            }
            T *const base = result[i].second.data();
            size_t remaining = rCnt;
            size_t offset = 0;
            while(remaining > 0)
            {
                const int chunk = static_cast<int>(std::min(remaining, MPI_SPARSE_CHUNK));
                MPI_Request request;
                MPI_Irecv(base + offset, chunk, dtype, recvFrom, tag, comm, &request);
                requests.push_back(request);
                offset += static_cast<size_t>(chunk);
                remaining -= static_cast<size_t>(chunk);
            }
        }

        const auto outStartIt = std::upper_bound(outgoingRanks.begin(), outgoingRanks.end(), myRank);
        const size_t outStartIdx = static_cast<size_t>(outStartIt - outgoingRanks.begin());
        const size_t outCount = outgoingRanks.size();
        for(size_t k = 0; k < outCount; ++k)
        {
            const rank_t sendTo = outgoingRanks[(outStartIdx + k) % outCount];
            if(sendTo == myRank)
            {
                continue;
            }
            const T *const base = data[sendTo].data();
            size_t remaining = sendCounts[sendTo];
            size_t offset = 0;
            while(remaining > 0)
            {
                const int chunk = static_cast<int>(std::min(remaining, MPI_SPARSE_CHUNK));
                MPI_Request request;
                MPI_Isend(base + offset, chunk, dtype, sendTo, tag, comm, &request);
                requests.push_back(request);
                offset += static_cast<size_t>(chunk);
                remaining -= static_cast<size_t>(chunk);
            }
        }

        if(!requests.empty())
        {
            MPI_Waitall(MPI_serialize_count_to_int(requests.size(), "MPI_Exchange_sparse_by_rank"),
                        requests.data(), MPI_STATUSES_IGNORE);
        }

        return result;
    }

    Serializer send;
    std::vector<size_t> sendBytes(size, 0);
    std::vector<size_t> sendOffsets(size, 0);
    std::vector<rank_t> outgoingRanks;

    size_t totalSend = 0;
    for(rank_t _rank = 0; _rank < size; _rank++)
    {
        sendOffsets[_rank] = totalSend;
        const size_t bytes = MPI_insert_sparse_payload<T>(send, data[_rank]);
        sendBytes[_rank] = bytes;
        totalSend += bytes;
        if(bytes > 0)
        {
            outgoingRanks.push_back(_rank);
        }
    }

    std::vector<size_t> recvBytes(size, 0);
    {
        std::vector<long long> sendLL(size), recvLL(size);
        for(rank_t r = 0; r < size; r++)
        {
            sendLL[r] = static_cast<long long>(sendBytes[r]);
        }
        MPI_Alltoall(sendLL.data(), 1, MPI_LONG_LONG, recvLL.data(), 1, MPI_LONG_LONG, comm);
        for(rank_t r = 0; r < size; r++)
        {
            recvBytes[r] = static_cast<size_t>(recvLL[r]);
        }
    }

    std::vector<rank_t> incomingRanks;
    for(rank_t _rank = 0; _rank < size; _rank++)
    {
        if(recvBytes[_rank] > 0)
        {
            incomingRanks.push_back(_rank);
        }
    }

    rank_t myRank;
    MPI_Comm_rank(comm, &myRank);

    std::vector<size_t> recvOffsets(incomingRanks.size(), 0);
    size_t totalRecv = 0;
    for(size_t i = 0; i < incomingRanks.size(); ++i)
    {
        recvOffsets[i] = totalRecv;
        totalRecv += recvBytes[incomingRanks[i]];
    }

    Serializer recvBuf;
    if(totalRecv > 0)
    {
        recvBuf.resize(totalRecv);
    }

    std::vector<MPI_Request> requests;
    requests.reserve(incomingRanks.size() + outgoingRanks.size());

    char *const recvBase = recvBuf.getData();
    for(size_t i = 0; i < incomingRanks.size(); ++i)
    {
        const rank_t recvFrom = incomingRanks[i];
        const size_t rBytes = recvBytes[recvFrom];
        if(recvFrom == myRank)
        {
            std::memcpy(recvBase + recvOffsets[i],
                        send.getData() + sendOffsets[myRank],
                        rBytes);
            continue;
        }
        char *const base = recvBase + recvOffsets[i];
        size_t remaining = rBytes;
        size_t offset = 0;
        while(remaining > 0)
        {
            const int chunk = static_cast<int>(std::min(remaining, MPI_SPARSE_CHUNK));
            MPI_Request request;
            MPI_Irecv(base + offset, chunk, MPI_BYTE, recvFrom, tag, comm, &request);
            requests.push_back(request);
            offset += static_cast<size_t>(chunk);
            remaining -= static_cast<size_t>(chunk);
        }
    }

    const char *const sendBase = send.getData();
    const auto outStartIt = std::upper_bound(outgoingRanks.begin(), outgoingRanks.end(), myRank);
    const size_t outStartIdx = static_cast<size_t>(outStartIt - outgoingRanks.begin());
    const size_t outCount = outgoingRanks.size();
    for(size_t k = 0; k < outCount; ++k)
    {
        const rank_t sendTo = outgoingRanks[(outStartIdx + k) % outCount];
        if(sendTo == myRank)
        {
            continue;
        }
        const char *const base = sendBase + sendOffsets[sendTo];
        size_t remaining = sendBytes[sendTo];
        size_t offset = 0;
        while(remaining > 0)
        {
            const int chunk = static_cast<int>(std::min(remaining, MPI_SPARSE_CHUNK));
            MPI_Request request;
            MPI_Isend(base + offset, chunk, MPI_BYTE, sendTo, tag, comm, &request);
            requests.push_back(request);
            offset += static_cast<size_t>(chunk);
            remaining -= static_cast<size_t>(chunk);
        }
    }

    if(!requests.empty())
    {
        MPI_Waitall(MPI_serialize_count_to_int(requests.size(), "MPI_Exchange_sparse_by_rank"),
                    requests.data(), MPI_STATUSES_IGNORE);
    }

    std::vector<std::pair<rank_t, std::vector<T>>> result;
    result.reserve(incomingRanks.size());
    for(size_t i = 0; i < incomingRanks.size(); ++i)
    {
        const rank_t _rank = incomingRanks[i];
        std::vector<T> values;
        size_t bytesRead = MPI_extract_sparse_payload(recvBuf,
                                                      values,
                                                      recvOffsets[i],
                                                      recvBytes[_rank]);
        assert(bytesRead == recvBytes[_rank]);
        (void)bytesRead;
        result.emplace_back(_rank, std::move(values));
    }

    return result;
}

// ============================================================================
// Dense all-to-all
// ============================================================================

template<typename T, template<typename...> class Container, typename... Ts>
std::vector<std::vector<T>> MPI_Exchange_all_to_all(const std::vector<Container<T, Ts...>> &data, const MPI_Comm &comm)
{
    rank_t size;
    Serializer send;
    send.reset();
    MPI_Comm_size(comm, &size);
    assert(data.size() == size);
    
    std::vector<int> sendDisplacements(size, 0), recvDisplacements(size, 0);
    std::vector<int> sendCounts(size, 0), recvCounts(size, 0);

    for(rank_t _rank = 0; _rank < size; _rank++)
    {
        sendCounts[_rank] = static_cast<int>(send.insert_all(data[_rank]));
        if(_rank > 0)
        {
            sendDisplacements[_rank] = sendDisplacements[_rank - 1] + sendCounts[_rank - 1];
        }
    }

    int totalSize = 0;
    MPI_Alltoall(sendCounts.data(), 1, MPI_INT, recvCounts.data(), 1, MPI_INT, comm);

    for(rank_t _rank = 0; _rank < size; _rank++)
    {
        totalSize += recvCounts[_rank];
        if(_rank > 0)
        {
            recvDisplacements[_rank] = recvDisplacements[_rank - 1] + recvCounts[_rank - 1];
        }
    }

    Serializer recv;
    recv.reset();
    recv.resize(totalSize);

    MPI_Alltoallv(send.getData(), sendCounts.data(), sendDisplacements.data(), MPI_BYTE, recv.getData(), recvCounts.data(), recvDisplacements.data(), MPI_BYTE, comm);

    std::vector<std::vector<T>> result(size);
    for(rank_t _rank = 0; _rank < size; _rank++)
    {
        size_t bytesRead = recv.extract(result[_rank], recvDisplacements[_rank], recvCounts[_rank]);
        assert(bytesRead == static_cast<size_t>(recvCounts[_rank]));
        (void)bytesRead;
    }

    return result;
}

template<typename T, template<typename...> class Container, typename... Ts>
std::vector<std::vector<T>> MPI_Exchange_all_to_all_sparse(const std::vector<Container<T, Ts...>> &data,
                                                            const MPI_Comm &comm,
                                                            const int tag = MPI_EXCHANGE_SPARSE_TAG)
{
    rank_t size;
    MPI_Comm_size(comm, &size);

    std::vector<std::vector<T>> result(size);
    std::vector<std::pair<rank_t, std::vector<T>>> sparseResult = MPI_Exchange_sparse_by_rank(data, comm, tag);
    for(auto &[_rank, values] : sparseResult)
    {
        result[_rank] = std::move(values);
    }
    return result;
}

template<typename T>
std::vector<std::vector<T>> MPI_Exchange_all_to_all_serializers(std::vector<Serializer> &senders, const MPI_Comm &comm)
{
    rank_t size;
    MPI_Comm_size(comm, &size);
    if(static_cast<rank_t>(senders.size()) != size)
    {
        MpiUtilsError eo("MPI_Exchange_all_to_all_serializers: sender count must match communicator size");
        eo.addEntry("Sender count", senders.size());
        eo.addEntry("Comm size", size);
        throw eo;
    }

    static constexpr size_t MPI_CHUNK = static_cast<size_t>(std::numeric_limits<int>::max());

    static std::vector<Serializer> recvBuffers;
    recvBuffers.resize(size);
    for(rank_t r = 0; r < size; r++)
    {
        recvBuffers[r].reset();
    }

    std::vector<size_t> sendBytes(size);
    std::vector<size_t> recvBytes(size);
    std::vector<rank_t> outgoingRanks, incomingRanks;

    for(rank_t _rank = 0; _rank < size; _rank++)
    {
        sendBytes[_rank] = senders[_rank].size();
        if(sendBytes[_rank] > 0)
            outgoingRanks.push_back(_rank);
    }

    {
        std::vector<long long> sendLL(size), recvLL(size);
        for(rank_t r = 0; r < size; r++)
            sendLL[r] = static_cast<long long>(sendBytes[r]);
        MPI_Alltoall(sendLL.data(), 1, MPI_LONG_LONG,
                     recvLL.data(), 1, MPI_LONG_LONG, comm);
        for(rank_t r = 0; r < size; r++)
        {
            recvBytes[r] = static_cast<size_t>(recvLL[r]);
            if(recvBytes[r] > 0)
                incomingRanks.push_back(r);
        }
    }

    rank_t myRank;
    MPI_Comm_rank(comm, &myRank);

    if(sendBytes[myRank] > 0)
    {
        recvBuffers[myRank].resize(sendBytes[myRank]);
        std::memcpy(recvBuffers[myRank].getData(),
                    senders[myRank].getData(),
                    sendBytes[myRank]);
        senders[myRank].reset();
    }

    for(rank_t step = 1; step < size; step++)
    {
        rank_t sendTo   = (myRank + step) % size;
        rank_t recvFrom = (myRank - step + size) % size;

        size_t sBytes = sendBytes[sendTo];
        size_t rBytes = recvBytes[recvFrom];

        if(sBytes == 0 && rBytes == 0)
        {
            continue;
        }

        if(rBytes > 0)
        {
            recvBuffers[recvFrom].resize(rBytes);
        }

        std::vector<MPI_Request> requests;

        if(rBytes > 0)
        {
            char *base = recvBuffers[recvFrom].getData();
            size_t remaining = rBytes;
            size_t offset = 0;
            while(remaining > 0)
            {
                int chunk = static_cast<int>(std::min(remaining, MPI_CHUNK));
                MPI_Request req;
                MPI_Irecv(base + offset, chunk, MPI_BYTE, recvFrom,
                          MPI_EXCHANGE_ALLTOALL_TAG, comm, &req);
                requests.push_back(req);
                offset += chunk;
                remaining -= chunk;
            }
        }

        if(sBytes > 0)
        {
            const char *base = reinterpret_cast<const char*>(senders[sendTo].getData());
            size_t remaining = sBytes;
            size_t offset = 0;
            while(remaining > 0)
            {
                int chunk = static_cast<int>(std::min(remaining, MPI_CHUNK));
                MPI_Request req;
                MPI_Isend(base + offset, chunk, MPI_BYTE, sendTo,
                          MPI_EXCHANGE_ALLTOALL_TAG, comm, &req);
                requests.push_back(req);
                offset += chunk;
                remaining -= chunk;
            }
        }

        if(!requests.empty())
        {
            MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
        }

        senders[sendTo].reset();
    }

    std::vector<std::vector<T>> result(size);
    for(rank_t _rank : incomingRanks)
    {
        size_t bytesRead = recvBuffers[_rank].extract(result[_rank], 0, recvBytes[_rank]);
        assert(bytesRead == recvBytes[_rank]);
        (void)bytesRead;
    }

    mpi_utils_detail::release_oversized_serializers(senders);
    mpi_utils_detail::release_oversized_serializers(recvBuffers);

    return result;
}

// ============================================================================
// Exchange by correspondents / ownership
// ============================================================================

template<typename T, template<typename...> class Container, typename... Ts>
std::vector<std::vector<T>> MPI_Exchange_by_ranks(const std::vector<Container<T, Ts...>> &data,
                                                   const std::vector<rank_t> &correspondents,
                                                   const MPI_Comm &comm)
{
    rank_t rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if(data.size() != correspondents.size())
    {
        MpiUtilsError eo("MPI_Exchange_by_ranks: data and correspondents size mismatch");
        eo.addEntry("Data size", data.size());
        eo.addEntry("Correspondents size", correspondents.size());
        throw eo;
    }

    std::vector<Container<T, Ts...>> dataByRank(size);
    for(size_t i = 0; i < correspondents.size(); i++)
    {
        const rank_t _rank = correspondents[i];
        if(_rank < 0 or _rank >= size)
        {
            MpiUtilsError eo("MPI_Exchange_by_ranks: correspondent rank out of range");
            eo.addEntry("My rank", rank);
            eo.addEntry("Correspondent rank", _rank);
            eo.addEntry("Comm size", size);
            throw eo;
        }
        dataByRank[_rank] = data[i];
    }

    std::vector<std::vector<T>> result(correspondents.size());
    std::vector<std::pair<rank_t, std::vector<T>>> sparseResult = MPI_Exchange_sparse_by_rank(dataByRank, comm, MPI_EXCHANGE_ALLTOALL_TAG);
    for(auto &[_senderRank, values] : sparseResult)
    {
        auto it = std::find(correspondents.cbegin(), correspondents.cend(), _senderRank);
        if(it == correspondents.cend())
        {
            MpiUtilsError eo("MPI_Exchange_by_ranks: received from an unexpected rank");
            eo.addEntry("My rank", rank);
            eo.addEntry("Received from", _senderRank);
            eo.addEntry("Correspondents", correspondents);
            throw eo;
        }

        result[static_cast<size_t>(std::distance(correspondents.cbegin(), it))] = std::move(values);
    }

    return result;
}

template<typename T, typename FunctionType = std::function<rank_t(const T&)>>
std::vector<std::vector<T>> MPI_Exchange_by_ownership_by_ranks(const std::vector<T> &data, const FunctionType &ownership, const MPI_Comm &comm)
{
	rank_t rank, size;
	MPI_Comm_rank(comm, &rank);
	MPI_Comm_size(comm, &size);

	std::vector<std::vector<T>> dataByRanks(size);
	for(const T &value : data)
	{
		rank_t _rank = ownership(value);
		if(_rank < 0 or _rank >= size)
		{
			MpiUtilsError eo("MPI_Exchange_by_ownership_by_ranks: ownership function returned invalid rank");
			eo.addEntry("Rank", _rank);
			eo.addEntry("Size", size);
			throw eo;
		}
		dataByRanks[_rank].push_back(value);
	}

	return MPI_Exchange_all_to_all(dataByRanks, comm);
}

template<typename T, typename FunctionType = std::function<rank_t(const T&)>>
std::vector<T> MPI_Exchange_by_ownership(const std::vector<T> &data, const FunctionType &ownership, const MPI_Comm &comm)
{
	std::vector<std::vector<T>> exchangedData = MPI_Exchange_by_ownership_by_ranks(data, ownership, comm);
	std::vector<T> result;
	for(const std::vector<T> &values : exchangedData)
	{
		result.insert(result.end(), values.cbegin(), values.cend());
	}
	return result;
}

// ============================================================================
// Request-reply exchange
// ============================================================================

template<typename T, typename Index_T = size_t>
std::vector<std::vector<T>> MPI_Ask_data(const std::vector<rank_t> &correspondents, const std::vector<T> &myData, const std::vector<std::vector<Index_T>> &myRequestedIndices = std::vector<std::vector<Index_T>>())
{
    rank_t rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::vector<rank_t> allRanks(size);
    std::iota(allRanks.begin(), allRanks.end(), 0);

    std::vector<std::vector<Index_T>> indicesToSend(size);
    for(size_t i = 0; i < correspondents.size(); i++)
    {
        const rank_t &_rank = correspondents[i];
        indicesToSend[_rank] = myRequestedIndices[i];
    }

    std::vector<std::vector<Index_T>> requestedIndices = MPI_Exchange_all_to_all(indicesToSend, MPI_COMM_WORLD);

    std::vector<std::vector<T>> resultOfAllRanks = MPI_exchange_data_indexed(allRanks, myData, requestedIndices);
    assert(resultOfAllRanks.size() == size);
    std::vector<std::vector<T>> resultByRanks;

    for(rank_t _rank : correspondents)
    {
        resultByRanks.emplace_back(resultOfAllRanks[_rank]);
    }

    return resultByRanks;
}

// ============================================================================
// Even distribution across ranks
// ============================================================================

template<typename T>
void MPI_Distribute(std::vector<T> &data, const MPI_Comm &comm)
{
    static_assert(sizeof(size_t) == sizeof(unsigned long long),
                  "MPI_UNSIGNED_LONG_LONG size mismatch with size_t");

    rank_t rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    size_t localCount = data.size();
    std::vector<size_t> counts(size);
    MPI_Allgather(&localCount, 1, MPI_UNSIGNED_LONG_LONG,
                  counts.data(), 1, MPI_UNSIGNED_LONG_LONG, comm);

    size_t total = 0;
    for (rank_t r = 0; r < size; r++)
        total += counts[r];

    if (total == 0) return;

    size_t base = total / size;
    size_t remainder = total % size;

    std::vector<size_t> curPfx(size + 1, 0), tgtPfx(size + 1, 0);
    for (rank_t r = 0; r < size; r++)
    {
        curPfx[r + 1] = curPfx[r] + counts[r];
        tgtPfx[r + 1] = tgtPfx[r] + base + (static_cast<size_t>(r) < remainder ? 1 : 0);
    }

    size_t myStart = curPfx[rank];
    size_t myEnd   = curPfx[rank + 1];

    std::vector<std::vector<T>> sendData(size);
    size_t keepBegin = localCount, keepEnd = 0;

    for (rank_t r = 0; r < size; r++)
    {
        size_t oStart = std::max(myStart, tgtPfx[r]);
        size_t oEnd   = std::min(myEnd,   tgtPfx[r + 1]);
        if (oStart >= oEnd) continue;

        size_t lStart = oStart - myStart;
        size_t lEnd   = oEnd   - myStart;
        if (r == rank)
        {
            keepBegin = lStart;
            keepEnd   = lEnd;
        }
        else
        {
            sendData[r].assign(
                std::make_move_iterator(data.begin() + lStart),
                std::make_move_iterator(data.begin() + lEnd));
        }
    }

    std::vector<T> kept;
    if (keepBegin < keepEnd)
        kept.assign(
            std::make_move_iterator(data.begin() + keepBegin),
            std::make_move_iterator(data.begin() + keepEnd));

    data.clear();

    auto received = MPI_Exchange_all_to_all(sendData, comm);

    size_t targetCount = base + (static_cast<size_t>(rank) < remainder ? 1 : 0);
    data = std::move(kept);
    data.reserve(targetCount);
    for (rank_t r = 0; r < size; r++)
        data.insert(data.end(),
            std::make_move_iterator(received[r].begin()),
            std::make_move_iterator(received[r].end()));
}

// ============================================================================
// Non-blocking sparse exchange (neighbor list)
// ============================================================================

struct SparseExchangeHandle
{
    std::vector<MPI_Request> requests;
    Serializer sendBuf;
    Serializer recvBuf;
    std::vector<int> neighbors;
    std::vector<int> recvCounts;
    std::vector<int> recvDisplacements;
    rank_t commSize;
};

template<typename T, template<typename...> class Container, typename... Ts>
SparseExchangeHandle MPI_Iexchange_sparse_start(const std::vector<Container<T, Ts...>> &data,
                                                 const std::vector<int> &neighbors,
                                                 const MPI_Comm &comm)
{
    SparseExchangeHandle h;
    MPI_Comm_size(comm, &h.commSize);
    h.neighbors = neighbors;
    int degree = static_cast<int>(neighbors.size());

    std::vector<int> sendCounts(degree, 0);
    std::vector<int> sendDisplacements(degree, 0);
    for(int i = 0; i < degree; i++)
    {
        sendCounts[i] = static_cast<int>(h.sendBuf.insert_all(data[neighbors[i]]));
        if(i > 0)
        {
            sendDisplacements[i] = sendDisplacements[i - 1] + sendCounts[i - 1];
        }
    }

    h.recvCounts.resize(degree);
    std::vector<MPI_Request> countReqs(2 * degree);
    for(int i = 0; i < degree; i++)
    {
        MPI_Irecv(&h.recvCounts[i], 1, MPI_INT, neighbors[i],
                  MPI_IEXCHANGE_SPARSE_TAG, comm, &countReqs[i]);
    }
    for(int i = 0; i < degree; i++)
    {
        MPI_Isend(&sendCounts[i], 1, MPI_INT, neighbors[i],
                  MPI_IEXCHANGE_SPARSE_TAG, comm, &countReqs[degree + i]);
    }
    MPI_Waitall(2 * degree, countReqs.data(), MPI_STATUSES_IGNORE);
    h.recvDisplacements.resize(degree, 0);
    size_t totalRecv = 0;
    for(int i = 0; i < degree; i++)
    {
        if(i > 0)
        {
            h.recvDisplacements[i] = h.recvDisplacements[i - 1] + h.recvCounts[i - 1];
        }
        totalRecv += h.recvCounts[i];
    }
    h.recvBuf.resize(totalRecv);

    h.requests.resize(2 * degree);
    for(int i = 0; i < degree; i++)
    {
        MPI_Irecv(h.recvBuf.getData() + h.recvDisplacements[i],
                  h.recvCounts[i], MPI_BYTE, neighbors[i],
                  MPI_IEXCHANGE_SPARSE_TAG + 1, comm, &h.requests[i]);
    }
    for(int i = 0; i < degree; i++)
    {
        char *ptr = h.sendBuf.getData() + sendDisplacements[i];
        MPI_Isend(ptr, sendCounts[i], MPI_BYTE, neighbors[i],
                  MPI_IEXCHANGE_SPARSE_TAG + 1, comm, &h.requests[degree + i]);
    }

    return h;
}

template<typename T>
std::vector<std::vector<T>> MPI_Iexchange_sparse_wait(SparseExchangeHandle &h)
{
    if(!h.requests.empty())
    {
        MPI_Waitall(static_cast<int>(h.requests.size()), h.requests.data(), MPI_STATUSES_IGNORE);
    }

    std::vector<std::vector<T>> result(h.commSize);
    int degree = static_cast<int>(h.neighbors.size());
    for(int i = 0; i < degree; i++)
    {
        rank_t srcRank = h.neighbors[i];
        if(h.recvCounts[i] > 0)
        {
            h.recvBuf.extract(result[srcRank], static_cast<size_t>(h.recvDisplacements[i]),
                              static_cast<size_t>(h.recvCounts[i]));
        }
    }

    return result;
}

// ============================================================================
// Flat sparse exchange (T::FLAT_BYTE_SIZE / dumpFlat / loadFlat)
// ============================================================================

struct FlatSparseHandle
{
    std::vector<MPI_Request> countRequests;
    std::vector<MPI_Request> payloadRequests;
    std::vector<char> sendBuf;
    std::vector<char> recvBuf;
    std::vector<std::vector<char>> peerRecvBufs;
    std::vector<int> sendCounts;
    std::vector<int> sendDisplacements;
    std::vector<int> recvCounts;
    std::vector<int> recvDisplacements;
    std::vector<int> neighbors;
    rank_t commSize;
};

template<typename T>
FlatSparseHandle MPI_flat_sparse_pack_and_post_counts(
    const std::vector<std::vector<T>> &data,
    const std::vector<int> &neighbors,
    const MPI_Comm &comm)
{
    FlatSparseHandle h;
    MPI_Comm_size(comm, &h.commSize);
    h.neighbors = neighbors;
    int degree = static_cast<int>(neighbors.size());

    constexpr size_t NODE_SIZE = T::FLAT_BYTE_SIZE;

    h.sendCounts.resize(degree, 0);
    h.sendDisplacements.resize(degree, 0);
    size_t totalSend = 0;
    for(int i = 0; i < degree; i++)
    {
        size_t const valueCount = data[neighbors[i]].size();
        if(valueCount > static_cast<size_t>(
                std::numeric_limits<int>::max()) / NODE_SIZE)
            throw MpiUtilsError(
                "Flat sparse peer send exceeds MPI int byte count");
        size_t const peerBytes = valueCount * NODE_SIZE;
        if(totalSend > static_cast<size_t>(
                std::numeric_limits<int>::max()) - peerBytes)
            throw MpiUtilsError(
                "Flat sparse cumulative send exceeds MPI int displacement");
        h.sendCounts[i] = static_cast<int>(peerBytes);
        h.sendDisplacements[i] = static_cast<int>(totalSend);
        totalSend += peerBytes;
    }

    h.sendBuf.resize(totalSend);
    for(int i = 0; i < degree; i++)
    {
        const std::vector<T> &vec = data[neighbors[i]];
        if(vec.empty())
            continue;
        char *dst = h.sendBuf.data() + h.sendDisplacements[i];
        for(size_t j = 0; j < vec.size(); j++)
        {
            vec[j].dumpFlat(dst + j * NODE_SIZE);
        }
    }

    h.recvCounts.resize(degree);
    h.countRequests.resize(2 * degree);
    for(int i = 0; i < degree; i++)
    {
        MPI_Irecv(&h.recvCounts[i], 1, MPI_INT, neighbors[i],
                  MPI_FLAT_SPARSE_COUNT_TAG, comm, &h.countRequests[i]);
    }
    for(int i = 0; i < degree; i++)
    {
        MPI_Isend(&h.sendCounts[i], 1, MPI_INT, neighbors[i],
                  MPI_FLAT_SPARSE_COUNT_TAG, comm, &h.countRequests[degree + i]);
    }

    return h;
}

inline void MPI_flat_sparse_post_payload(FlatSparseHandle &h, const MPI_Comm &comm)
{
    int degree = static_cast<int>(h.neighbors.size());

    if(!h.countRequests.empty())
    {
        MPI_Waitall(static_cast<int>(h.countRequests.size()),
                    h.countRequests.data(), MPI_STATUSES_IGNORE);
    }

    h.recvDisplacements.resize(degree, 0);
    size_t totalRecv = 0;
    for(int i = 0; i < degree; i++)
    {
        if(h.recvCounts[i] < 0)
            throw MpiUtilsError(
                "Flat sparse receive has a negative MPI byte count");
        h.recvDisplacements[i] = static_cast<int>(totalRecv);
        size_t const peerBytes = static_cast<size_t>(h.recvCounts[i]);
        if(totalRecv > static_cast<size_t>(
                std::numeric_limits<int>::max()) - peerBytes)
            throw MpiUtilsError(
                "Flat sparse cumulative receive exceeds MPI int displacement");
        totalRecv += peerBytes;
    }
    h.recvBuf.resize(totalRecv);

    h.payloadRequests.resize(2 * degree);
    for(int i = 0; i < degree; i++)
    {
        void *recvPtr = h.recvCounts[i] == 0 ? nullptr :
            static_cast<void *>(h.recvBuf.data() + h.recvDisplacements[i]);
        MPI_Irecv(recvPtr,
                  h.recvCounts[i], MPI_BYTE, h.neighbors[i],
                  MPI_FLAT_SPARSE_DATA_TAG, comm, &h.payloadRequests[i]);
    }
    for(int i = 0; i < degree; i++)
    {
        const void *sendPtr = h.sendCounts[i] == 0 ? nullptr :
            static_cast<const void *>(h.sendBuf.data() + h.sendDisplacements[i]);
        MPI_Isend(sendPtr,
                  h.sendCounts[i], MPI_BYTE, h.neighbors[i],
                  MPI_FLAT_SPARSE_DATA_TAG, comm, &h.payloadRequests[degree + i]);
    }
}

inline void MPI_flat_sparse_post_peer_payload(
    FlatSparseHandle &h, const MPI_Comm &comm)
{
    int const degree = static_cast<int>(h.neighbors.size());
    if(!h.countRequests.empty())
    {
        MPI_Waitall(static_cast<int>(h.countRequests.size()),
                    h.countRequests.data(), MPI_STATUSES_IGNORE);
    }

    h.peerRecvBufs.clear();
    h.peerRecvBufs.resize(static_cast<size_t>(degree));
    for(int i = 0; i < degree; ++i)
    {
        if(h.recvCounts[i] < 0)
            throw MpiUtilsError(
                "Flat sparse peer receive has a negative MPI byte count");
        h.peerRecvBufs[static_cast<size_t>(i)].resize(
            static_cast<size_t>(h.recvCounts[i]));
    }

    h.payloadRequests.resize(2 * degree);
    for(int i = 0; i < degree; ++i)
    {
        std::vector<char>& peer = h.peerRecvBufs[static_cast<size_t>(i)];
        void *recvPtr = peer.empty() ? nullptr :
            static_cast<void *>(peer.data());
        MPI_Irecv(recvPtr, h.recvCounts[i], MPI_BYTE, h.neighbors[i],
                  MPI_FLAT_SPARSE_DATA_TAG, comm, &h.payloadRequests[i]);
    }
    for(int i = 0; i < degree; ++i)
    {
        const void *sendPtr = h.sendCounts[i] == 0 ? nullptr :
            static_cast<const void *>(h.sendBuf.data() + h.sendDisplacements[i]);
        MPI_Isend(sendPtr, h.sendCounts[i], MPI_BYTE, h.neighbors[i],
                  MPI_FLAT_SPARSE_DATA_TAG, comm,
                  &h.payloadRequests[degree + i]);
    }
}

inline void MPI_flat_sparse_wait_payload(FlatSparseHandle &h)
{
    if(!h.payloadRequests.empty())
    {
        MPI_Waitall(static_cast<int>(h.payloadRequests.size()),
                    h.payloadRequests.data(), MPI_STATUSES_IGNORE);
    }
    std::vector<MPI_Request>().swap(h.countRequests);
    std::vector<MPI_Request>().swap(h.payloadRequests);
    // Payload sends are complete.  Do not retain the packed send copy while
    // the caller builds its receive-side data structure.
    std::vector<char>().swap(h.sendBuf);
}

template<typename T, typename Visitor>
void MPI_flat_sparse_visit_received_by_peer(
    FlatSparseHandle &h, Visitor &&visitor)
{
    constexpr size_t NODE_SIZE = T::FLAT_BYTE_SIZE;
    int const degree = static_cast<int>(h.neighbors.size());
    if(h.peerRecvBufs.size() != static_cast<size_t>(degree))
        throw MpiUtilsError("Flat sparse peer receive storage is incomplete");

    std::vector<int> rankOrderedSlots(static_cast<size_t>(degree));
    std::iota(rankOrderedSlots.begin(), rankOrderedSlots.end(), 0);
    // Preserve the rank-major order of MPI_flat_sparse_wait.  Gravity tree
    // aggregation is deterministic for a fixed insertion order.
    std::sort(rankOrderedSlots.begin(), rankOrderedSlots.end(),
        [&](int const left, int const right)
        {
            return h.neighbors[left] < h.neighbors[right];
        });

    for(int const neighborSlot : rankOrderedSlots)
    {
        int const byteCount = h.recvCounts[neighborSlot];
        std::vector<char>& peer =
            h.peerRecvBufs[static_cast<size_t>(neighborSlot)];
        if(byteCount < 0 ||
           static_cast<size_t>(byteCount) != peer.size() ||
           peer.size() % NODE_SIZE != 0)
            throw MpiUtilsError(
                "Flat sparse peer receive byte count is not a valid payload");
        rank_t const srcRank = h.neighbors[neighborSlot];
        size_t const count = peer.size() / NODE_SIZE;
        for(size_t j = 0; j < count; ++j)
        {
            T value;
            value.loadFlat(peer.data() + j * NODE_SIZE);
            visitor(srcRank, value);
        }
        std::vector<char>().swap(peer);
    }
    std::vector<std::vector<char>>().swap(h.peerRecvBufs);
}

template<typename T>
std::vector<std::vector<T>> MPI_flat_sparse_wait(FlatSparseHandle &h)
{
    MPI_flat_sparse_wait_payload(h);

    constexpr size_t NODE_SIZE = T::FLAT_BYTE_SIZE;
    int degree = static_cast<int>(h.neighbors.size());
    std::vector<std::vector<T>> result(h.commSize);

    for(int i = 0; i < degree; i++)
    {
        rank_t srcRank = h.neighbors[i];
        size_t nBytes = static_cast<size_t>(h.recvCounts[i]);
        if(nBytes == 0)
        {
            continue;
        }
        size_t count = nBytes / NODE_SIZE;
        result[srcRank].resize(count);
        const char *src = h.recvBuf.data() + h.recvDisplacements[i];
        for(size_t j = 0; j < count; j++)
        {
            result[srcRank][j].loadFlat(src + j * NODE_SIZE);
        }
    }

    std::vector<char>().swap(h.recvBuf);

    return result;
}

// ============================================================================
// Graph-neighbor sparse exchange
// ============================================================================

template<typename T, template<typename...> class Container, typename... Ts>
std::vector<std::vector<T>> MPI_Exchange_sparse(const std::vector<Container<T, Ts...>> &data, const MPI_Comm &comm)
{
    rank_t rank, size;
    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);
    assert(static_cast<rank_t>(data.size()) == size);

    std::vector<int> neighbors;
    for(rank_t r = 0; r < size; r++)
    {
        if(!data[r].empty())
        {
            neighbors.push_back(r);
        }
    }

    int degree = static_cast<int>(neighbors.size());
    MPI_Comm graphComm;
    MPI_Dist_graph_create(comm, 1, &rank, &degree,
                          neighbors.data(), MPI_UNWEIGHTED,
                          MPI_INFO_NULL, 0, &graphComm);

    int indegree = 0, outdegree = 0, weighted = 0;
    MPI_Dist_graph_neighbors_count(graphComm, &indegree, &outdegree, &weighted);

    std::vector<int> sources(indegree), destinations(outdegree);
    std::vector<int> srcWeights(indegree), destWeights(outdegree);
    MPI_Dist_graph_neighbors(graphComm, indegree, sources.data(), srcWeights.data(),
                             outdegree, destinations.data(), destWeights.data());

    Serializer sendBuf;
    std::vector<int> sendCounts(outdegree, 0);
    std::vector<int> sendDisplacements(outdegree, 0);
    for(int i = 0; i < outdegree; i++)
    {
        int destRank = destinations[i];
        sendCounts[i] = static_cast<int>(sendBuf.insert_all(data[destRank]));
        if(i > 0)
        {
            sendDisplacements[i] = sendDisplacements[i - 1] + sendCounts[i - 1];
        }
    }

    std::vector<int> recvCounts(indegree);
    MPI_Neighbor_alltoall(sendCounts.data(), 1, MPI_INT,
                          recvCounts.data(), 1, MPI_INT, graphComm);

    std::vector<int> recvDisplacements(indegree, 0);
    size_t totalRecv = 0;
    for(int i = 0; i < indegree; i++)
    {
        if(i > 0)
        {
            recvDisplacements[i] = recvDisplacements[i - 1] + recvCounts[i - 1];
        }
        totalRecv += recvCounts[i];
    }

    Serializer recvBuf;
    recvBuf.resize(totalRecv);
    MPI_Neighbor_alltoallv(sendBuf.getData(), sendCounts.data(), sendDisplacements.data(), MPI_BYTE,
                           recvBuf.getData(), recvCounts.data(), recvDisplacements.data(), MPI_BYTE, graphComm);

    MPI_Comm_free(&graphComm);

    std::vector<std::vector<T>> result(size);
    for(int i = 0; i < indegree; i++)
    {
        rank_t srcRank = sources[i];
        if(recvCounts[i] > 0)
        {
            recvBuf.extract(result[srcRank], static_cast<size_t>(recvDisplacements[i]),
                            static_cast<size_t>(recvCounts[i]));
        }
    }

    return result;
}

#endif // MPI_UTILS_MPI_ALLTOALL_HPP
