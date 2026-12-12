#ifndef MPI_UTILS_MPI_EXCHANGE_HPP
#define MPI_UTILS_MPI_EXCHANGE_HPP

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <typeinfo>
#include <vector>
#include <mpi.h>
#include "serialize/Serializer.hpp"
#include "MpiUtilsError.hpp"

#define MPI_EXCHANGE_TAG 5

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
inline std::vector<Serializer> exchange_serialized(const std::vector<rank_t> &correspondents, const std::vector<Serializer> &senders, const char *typeName)
{
	std::vector<MPI_Request> req(correspondents.size());
	for(size_t i = 0; i < correspondents.size(); ++i)
	{
		MPI_Isend((senders[i].size() > 0)? senders[i].getData() : NULL, senders[i].size(), MPI_CHAR, correspondents[i], MPI_EXCHANGE_TAG, MPI_COMM_WORLD, &req[i]);
	}

	std::vector<Serializer> receivers(correspondents.size());
	for(size_t i = 0; i < correspondents.size(); ++i)
	{
		MPI_Status status;
		MPI_Probe(MPI_ANY_SOURCE, MPI_EXCHANGE_TAG, MPI_COMM_WORLD, &status);
		int count;
		MPI_Get_count(&status, MPI_CHAR, &count);
		size_t location = std::distance(correspondents.begin(), std::find(correspondents.begin(), correspondents.end(), status.MPI_SOURCE));
		if(location >= correspondents.size())
		{
			MpiUtilsError eo("Bad location in mpi exchange");
			eo.addEntry("Type", typeName);
			eo.addEntry("Location (Index)", location);
			eo.addEntry("Correspondents.size()", correspondents.size());
			throw eo;
		}
		receivers[location].resize(count);
		MPI_Recv(receivers[location].getData(), count, MPI_CHAR, status.MPI_SOURCE, status.MPI_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
	}
	if(not req.empty())
	{
		MPI_Waitall(static_cast<int>(correspondents.size()), &req[0], MPI_STATUSES_IGNORE);
	}
	MPI_Barrier(MPI_COMM_WORLD);
	return receivers;
}
} // namespace mpi_exchange_detail

/*!
\brief Sends data[indices[i]] (each with its `extent` values) to correspondents[i], and returns what each correspondent
sent. `parallelFor` packs and unpacks one correspondent per task (MPI_serial_for, or a parallel loop of the same call);
the MPI calls stay on the calling thread.
*/
template<typename T, typename Index_T = size_t, typename ParallelFor = MPI_serial_for>
std::vector<std::vector<T>> MPI_exchange_data_indexed(const std::vector<rank_t> &correspondents, const std::vector<T> &data, const std::vector<std::vector<Index_T>> &indices = std::vector<std::vector<Index_T>>(), const size_t &extent = 1, const ParallelFor &parallelFor = ParallelFor())
{
	std::vector<Serializer> senders(correspondents.size());
	parallelFor(correspondents.size(), [&](std::size_t i) { senders[i].insert_all_indexed(data, indices[i], extent); });
	const std::vector<Serializer> receivers = mpi_exchange_detail::exchange_serialized(correspondents, senders, typeid(T).name());
	std::vector<std::vector<T>> result(correspondents.size());
	parallelFor(correspondents.size(), [&](std::size_t i) { receivers[i].extract_all(result[i]); });
	return result;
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
