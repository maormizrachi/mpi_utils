#ifndef MPI_UTILS_MPI_EXCHANGE_HPP
#define MPI_UTILS_MPI_EXCHANGE_HPP

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <limits>
#include <type_traits>
#include <typeinfo>
#include <vector>
#include <mpi.h>
#include "serialize/Serializer.hpp"
#include "MpiUtilsError.hpp"

#define MPI_EXCHANGE_TAG 5
#ifndef MPI_EXCHANGE_COUNT_TAG
#define MPI_EXCHANGE_COUNT_TAG 1046
#endif

//! \brief Runs task(i) for i in [0, n) one after another. A parallel loop with the same call replaces it where the
//! tasks may run at once (the exchanges below pack and unpack one correspondent per task).
struct MPI_serial_for
{
	template<typename Task>
	void operator()(std::size_t n, const Task &task) const
	{
		for(std::size_t i = 0; i < n; ++i)
		{
			task(i);
		}
	}
};

namespace mpi_exchange_detail
{
// Sends senders[i] to correspondents[i], and receives one message from each correspondent: receivers[i] is the
// message of correspondents[i]. MPI calls only: the caller packs and unpacks.
// Uses known-peer non-blocking count + payload MPI_Irecv/MPI_Isend + MPI_Waitall with distinct tags, eliminating
// MPI_Probe(MPI_ANY_SOURCE) and the unconditional closing MPI_Barrier(MPI_COMM_WORLD).
// BarrierWaitSeconds (diagnostics only): retained for signature compatibility; remains unchanged (0 barrier wait).
inline std::vector<Serializer> exchange_serialized(const std::vector<rank_t> &correspondents, const std::vector<Serializer> &senders, const char *typeName, double *BarrierWaitSeconds = nullptr)
{
	(void)typeName;
	(void)BarrierWaitSeconds;

	const size_t n = correspondents.size();
	assert(senders.size() == n);
	std::vector<Serializer> receivers(n);
	if(n == 0)
	{
		return receivers;
	}

	int myRank = 0;
	MPI_Comm_rank(MPI_COMM_WORLD, &myRank);

	// Phase 1: known-peer non-blocking byte-count handshake (distinct tag guarantees back-to-back calls cannot collide
	// without a global MPI_Barrier, because no peer can start Phase 2 of call k+1 before both peers enter call k+1).
	std::vector<unsigned long long> sendCounts(n, 0);
	std::vector<unsigned long long> recvCounts(n, 0);
	std::vector<MPI_Request> requests;
	requests.reserve(2 * n);

	for(size_t i = 0; i < n; ++i)
	{
		sendCounts[i] = static_cast<unsigned long long>(senders[i].size());
		if(correspondents[i] == myRank)
		{
			recvCounts[i] = sendCounts[i];
			continue;
		}
		MPI_Request req;
		MPI_Irecv(&recvCounts[i], 1, MPI_UNSIGNED_LONG_LONG, correspondents[i], MPI_EXCHANGE_COUNT_TAG, MPI_COMM_WORLD, &req);
		requests.push_back(req);
	}

	const size_t startIdx = static_cast<size_t>(myRank) % n;
	for(size_t k = 0; k < n; ++k)
	{
		const size_t i = (startIdx + k) % n;
		if(correspondents[i] == myRank)
		{
			continue;
		}
		MPI_Request req;
		MPI_Isend(&sendCounts[i], 1, MPI_UNSIGNED_LONG_LONG, correspondents[i], MPI_EXCHANGE_COUNT_TAG, MPI_COMM_WORLD, &req);
		requests.push_back(req);
	}

	if(!requests.empty())
	{
		if(requests.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
		{
			throw MpiUtilsError("exchange_serialized: Phase 1 request count exceeds MPI int");
		}
		MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
	}

	// Phase 2: pre-post all non-zero payload MPI_Irecv directly into final buffers, then MPI_Isend + single MPI_Waitall.
	static constexpr size_t MPI_EXCHANGE_CHUNK = static_cast<size_t>(std::numeric_limits<int>::max());
	requests.clear();

	for(size_t i = 0; i < n; ++i)
	{
		const size_t rBytes = static_cast<size_t>(recvCounts[i]);
		if(rBytes == 0)
		{
			continue;
		}
		receivers[i].resize(rBytes);
		if(correspondents[i] == myRank)
		{
			std::memcpy(receivers[i].getData(), senders[i].getData(), rBytes);
			continue;
		}
		char *const base = receivers[i].getData();
		size_t remaining = rBytes;
		size_t offset = 0;
		while(remaining > 0)
		{
			const int chunk = static_cast<int>(std::min(remaining, MPI_EXCHANGE_CHUNK));
			MPI_Request req;
			MPI_Irecv(base + offset, chunk, MPI_CHAR, correspondents[i], MPI_EXCHANGE_TAG, MPI_COMM_WORLD, &req);
			requests.push_back(req);
			offset += static_cast<size_t>(chunk);
			remaining -= static_cast<size_t>(chunk);
		}
	}

	for(size_t k = 0; k < n; ++k)
	{
		const size_t i = (startIdx + k) % n;
		const size_t sBytes = static_cast<size_t>(sendCounts[i]);
		if(sBytes == 0 || correspondents[i] == myRank)
		{
			continue;
		}
		const char *const base = senders[i].getData();
		size_t remaining = sBytes;
		size_t offset = 0;
		while(remaining > 0)
		{
			const int chunk = static_cast<int>(std::min(remaining, MPI_EXCHANGE_CHUNK));
			MPI_Request req;
			MPI_Isend(base + offset, chunk, MPI_CHAR, correspondents[i], MPI_EXCHANGE_TAG, MPI_COMM_WORLD, &req);
			requests.push_back(req);
			offset += static_cast<size_t>(chunk);
			remaining -= static_cast<size_t>(chunk);
		}
	}

	if(!requests.empty())
	{
		if(requests.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
		{
			throw MpiUtilsError("exchange_serialized: Phase 2 request count exceeds MPI int");
		}
		MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
	}

	return receivers;
}
} // namespace mpi_exchange_detail

/*!
\brief Sends data[indices[i]] (each with its `extent` values) to correspondents[i], and returns what each correspondent
sent. `parallelFor` packs and unpacks one correspondent per task (MPI_serial_for, or a parallel loop of the same call);
the MPI calls stay on the calling thread.
BarrierWaitSeconds (diagnostics only): retained for signature compatibility; exchange_serialized no longer executes a closing MPI_Barrier.
*/
template<typename T, typename Index_T = size_t, typename ParallelFor = MPI_serial_for,
	std::enable_if_t<!std::is_convertible_v<ParallelFor, double*>, int> = 0>
std::vector<std::vector<T>> MPI_exchange_data_indexed(const std::vector<rank_t> &correspondents, const std::vector<T> &data, const std::vector<std::vector<Index_T>> &indices = std::vector<std::vector<Index_T>>(), const size_t &extent = 1, const ParallelFor &parallelFor = ParallelFor(), double *BarrierWaitSeconds = nullptr)
{
	std::vector<Serializer> senders(correspondents.size());
	parallelFor(correspondents.size(), [&](std::size_t i) { senders[i].insert_all_indexed(data, indices[i], extent); });
	const std::vector<Serializer> receivers = mpi_exchange_detail::exchange_serialized(correspondents, senders, typeid(T).name(), BarrierWaitSeconds);
	std::vector<std::vector<T>> result(correspondents.size());
	parallelFor(correspondents.size(), [&](std::size_t i) { receivers[i].extract_all(result[i]); });
	return result;
}

template<typename T, typename Index_T = size_t>
std::vector<std::vector<T>> MPI_exchange_data_indexed(const std::vector<rank_t> &correspondents, const std::vector<T> &data, const std::vector<std::vector<Index_T>> &indices, const size_t &extent, double *BarrierWaitSeconds)
{
	return MPI_exchange_data_indexed<T, Index_T, MPI_serial_for>(correspondents, data, indices, extent, MPI_serial_for(), BarrierWaitSeconds);
}

//! \brief Sends data[i] to correspondents[i], and returns what each correspondent sent (`parallelFor` as in MPI_exchange_data_indexed)
template<typename T, typename ParallelFor = MPI_serial_for>
std::vector<std::vector<T>> MPI_exchange_data(const std::vector<rank_t>& correspondents, const std::vector<std::vector<T>>& data, const ParallelFor &parallelFor = ParallelFor())
{
	std::vector<Serializer> senders(correspondents.size());
	parallelFor(correspondents.size(), [&](std::size_t i) { senders[i].insert_all(data[i]); });
	const std::vector<Serializer> receivers = mpi_exchange_detail::exchange_serialized(correspondents, senders, typeid(T).name());
	std::vector<std::vector<T>> result(correspondents.size());
	parallelFor(correspondents.size(), [&](std::size_t i) { receivers[i].extract_all(result[i]); });
	return result;
}

#endif // MPI_UTILS_MPI_EXCHANGE_HPP
