#ifndef THREE_PHASES_QUERY_AGENT_HPP
#define THREE_PHASES_QUERY_AGENT_HPP

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mpi_utils/mpi_alltoall.hpp>
#include <mpi_utils/serialize/Serializer.hpp>
#include "QueryAgent.hpp"

// Runs a batch in three phases, all ranks together: every query goes to the ranks its talk agent names (one
// exchange), the queries that came are answered (see QueryAgent::setParallelFor), and the answers go back
// (another exchange).
template<typename QueryData, typename AnswerType>
class ThreePhasesQueryAgent : public QueryAgent<QueryData, AnswerType>
{
public:
    ThreePhasesQueryAgent(const TalkAgent<QueryData> *talkAgent, AnswerAgent<QueryData, AnswerType> *answerAgent, bool sendToSelf = false, const MPI_Comm &comm = MPI_COMM_WORLD):
        QueryAgent<QueryData, AnswerType>(talkAgent, answerAgent, sendToSelf, comm)
    {};

    QueryBatchInfo<QueryData, AnswerType> runBatch(const std::vector<QueryData> &queries) override;

    inline std::vector<std::vector<size_t>> &getRecvData() override
    {
        return this->recvData;
    }

    inline std::vector<int> &getRecvProc() override
    {
        return this->recvProcessorsRanks;
    }

    inline void SetBatchTrace(QueryBatchTrace *Trace) override
    {
        this->BatchTrace = Trace;
    }

private:
    QueryBatchTrace *BatchTrace = nullptr;
    // The ranks that sent answers with values, in the order they first did (over the batches), and for each,
    // where the values it sent in the last batch are in that batch's result
    std::vector<int> recvProcessorsRanks;
    std::vector<std::vector<size_t>> recvData;
};

template<typename QueryData, typename AnswerType>
QueryBatchInfo<QueryData, AnswerType> ThreePhasesQueryAgent<QueryData, AnswerType>::runBatch(const std::vector<QueryData> &queries)
{
    using SubQuery = SubQueryData<QueryData>;
    using SubAnswer = SubQueryAnswer<AnswerType>;
    using TraceClock = std::chrono::steady_clock;
    const auto secondsSince = [](const auto &start) { return std::chrono::duration<double>(TraceClock::now() - start).count(); };

    QueryBatchTrace *const Trace = this->BatchTrace;
    if(Trace != nullptr)
    {
        *Trace = QueryBatchTrace();
    }

    QueryBatchInfo<QueryData, AnswerType> batch;
    batch.dataByRanks.resize(this->size);

    // 1. Every query to the ranks that may have values for it
    const auto submitStart = TraceClock::now();
    std::vector<std::vector<SubQuery>> toRanks(this->size);
    size_t subQueriesSent = 0;
    batch.queriesAnswers.reserve(queries.size());
    for(const QueryData &query : queries)
    {
        const size_t id = batch.queriesAnswers.size();
        batch.queriesAnswers.push_back({query, id, {}, {}});
        if(this->size == 1 and not this->sendToSelf)
        {
            continue;
        }
        for(const int &rank : this->talkAgent->getTalkList(query))
        {
            if(rank != this->rank or this->sendToSelf)
            {
                toRanks[rank].emplace_back(query, id);
                ++subQueriesSent;
            }
        }
    }
    std::vector<int> expectedReplyPeers;
    expectedReplyPeers.reserve(static_cast<size_t>(this->size));
    for(int rank = 0; rank < this->size; ++rank)
    {
        if(not toRanks[rank].empty())
        {
            expectedReplyPeers.push_back(rank);
        }
    }
    auto start = TraceClock::now();
    std::vector<std::vector<SubQuery>> fromRanks = MPI_Exchange_all_to_all_sparse(toRanks, this->comm);
    const double sendExchangeSeconds = secondsSince(start);
    batch.communicatingSeconds += sendExchangeSeconds;
    if(Trace != nullptr)
    {
        Trace->SubmitSeconds += secondsSince(submitStart);
        Trace->SubQueriesSent = subQueriesSent;
    }

    // 2. The queries that came, by rank
    std::vector<int> replyDestPeers;
    std::vector<std::pair<int, SubQuery>> received;
    for(int rank = 0; rank < this->size; ++rank)
    {
        if(not fromRanks[rank].empty())
        {
            replyDestPeers.push_back(rank);
            for(SubQuery &subQuery : fromRanks[rank])
            {
                received.emplace_back(rank, std::move(subQuery));
            }
        }
    }
    start = TraceClock::now();
    std::vector<std::vector<AnswerType>> values = this->answerInRankOrder(received);
    const double answerSeconds = secondsSince(start);
    batch.answeringSeconds += answerSeconds;
    if(Trace != nullptr)
    {
        Trace->ServeSeconds += answerSeconds;
        Trace->QueriesAnswered = received.size();
    }

    // 3. The answers back (omit 0-hit SubAnswers so empty queries send zero wire bytes and skip empty peers)
    std::vector<std::vector<SubAnswer>> answersToRanks(this->size);
    for(size_t q = 0; q < received.size(); ++q)
    {
        if(values[q].empty())
        {
            continue;
        }
        answersToRanks[received[q].first].emplace_back(received[q].second.parent_id, std::move(values[q]));
    }
    start = TraceClock::now();
    // Known-peer Phase-3 reply: peers are the exact Phase-1 transpose (expectedReplyPeers <-> replyDestPeers),
    // avoiding a full comm_size MPI_Alltoall on every query batch while producing bit-identical answersFromRanks.
    std::vector<std::vector<SubAnswer>> answersFromRanks(this->size);
    if(not expectedReplyPeers.empty() || not replyDestPeers.empty())
    {
        constexpr int PHASE3_COUNT_TAG = 1109;
        constexpr int PHASE3_PAYLOAD_TAG = 1110;
        constexpr size_t CHUNK_MAX = static_cast<size_t>(std::numeric_limits<int>::max());

        Serializer sendBuf;
        std::vector<std::uint64_t> sendByteCounts(replyDestPeers.size(), 0);
        std::vector<size_t> sendOffsets(replyDestPeers.size(), 0);
        size_t selfDestIdx = replyDestPeers.size();
        for(size_t i = 0; i < replyDestPeers.size(); ++i)
        {
            const int destRank = replyDestPeers[i];
            if(destRank == this->rank)
            {
                selfDestIdx = i;
            }
            sendOffsets[i] = sendBuf.size();
            if(not answersToRanks[destRank].empty())
            {
                sendByteCounts[i] = static_cast<std::uint64_t>(
                    MPI_insert_sparse_payload<SubAnswer>(sendBuf, answersToRanks[destRank]));
            }
        }

        std::vector<std::uint64_t> recvByteCounts(expectedReplyPeers.size(), 0);
        const size_t countReqCap = expectedReplyPeers.size() + replyDestPeers.size();
        (void)MPI_serialize_count_to_int(countReqCap, "ThreePhasesQueryAgent::runBatch(counts)");
        std::vector<MPI_Request> requests;
        requests.reserve(countReqCap);
        for(size_t i = 0; i < expectedReplyPeers.size(); ++i)
        {
            const int srcRank = expectedReplyPeers[i];
            if(srcRank == this->rank)
            {
                if(selfDestIdx < sendByteCounts.size())
                {
                    recvByteCounts[i] = sendByteCounts[selfDestIdx];
                }
                continue;
            }
            MPI_Request req;
            MPI_Irecv(&recvByteCounts[i], 1, MPI_UINT64_T, srcRank, PHASE3_COUNT_TAG, this->comm, &req);
            requests.push_back(req);
        }
        const auto destStartIt = std::upper_bound(replyDestPeers.begin(), replyDestPeers.end(), this->rank);
        const size_t destStartIdx = static_cast<size_t>(destStartIt - replyDestPeers.begin());
        const size_t destCount = replyDestPeers.size();
        for(size_t k = 0; k < destCount; ++k)
        {
            const size_t i = (destStartIdx + k) % destCount;
            const int destRank = replyDestPeers[i];
            if(destRank == this->rank)
            {
                continue;
            }
            MPI_Request req;
            MPI_Isend(&sendByteCounts[i], 1, MPI_UINT64_T, destRank, PHASE3_COUNT_TAG, this->comm, &req);
            requests.push_back(req);
        }
        if(not requests.empty())
        {
            MPI_Waitall(static_cast<int>(requests.size()),
                        requests.data(), MPI_STATUSES_IGNORE);
        }

        std::vector<size_t> recvOffsets(expectedReplyPeers.size(), 0);
        size_t totalRecv = 0;
        for(size_t i = 0; i < expectedReplyPeers.size(); ++i)
        {
            recvOffsets[i] = totalRecv;
            totalRecv += static_cast<size_t>(recvByteCounts[i]);
        }
        Serializer recvBuf;
        if(totalRecv > 0)
        {
            recvBuf.resize(totalRecv);
        }

        size_t payloadReqCount = 0;
        for(size_t i = 0; i < expectedReplyPeers.size(); ++i)
        {
            const size_t rBytes = static_cast<size_t>(recvByteCounts[i]);
            if(rBytes == 0 || expectedReplyPeers[i] == this->rank)
            {
                continue;
            }
            const size_t chunks = (rBytes - 1) / CHUNK_MAX + 1;
            if(chunks > CHUNK_MAX - payloadReqCount)
            {
                (void)MPI_serialize_count_to_int(CHUNK_MAX + 1, "ThreePhasesQueryAgent::runBatch(payloads)");
            }
            payloadReqCount += chunks;
        }
        for(size_t i = 0; i < destCount; ++i)
        {
            const size_t sBytes = static_cast<size_t>(sendByteCounts[i]);
            if(sBytes == 0 || replyDestPeers[i] == this->rank)
            {
                continue;
            }
            const size_t chunks = (sBytes - 1) / CHUNK_MAX + 1;
            if(chunks > CHUNK_MAX - payloadReqCount)
            {
                (void)MPI_serialize_count_to_int(CHUNK_MAX + 1, "ThreePhasesQueryAgent::runBatch(payloads)");
            }
            payloadReqCount += chunks;
        }

        requests.clear();
        requests.reserve(payloadReqCount);
        char *const recvBase = recvBuf.getData();
        const char *const sendBase = sendBuf.getData();
        for(size_t i = 0; i < expectedReplyPeers.size(); ++i)
        {
            const size_t rBytes = static_cast<size_t>(recvByteCounts[i]);
            if(rBytes == 0)
            {
                continue;
            }
            const int srcRank = expectedReplyPeers[i];
            if(srcRank == this->rank)
            {
                if(selfDestIdx < sendOffsets.size())
                {
                    std::memcpy(recvBase + recvOffsets[i], sendBase + sendOffsets[selfDestIdx], rBytes);
                }
                continue;
            }
            char *const base = recvBase + recvOffsets[i];
            size_t remaining = rBytes;
            size_t offset = 0;
            while(remaining > 0)
            {
                const int chunk = static_cast<int>(std::min(remaining, CHUNK_MAX));
                MPI_Request req;
                MPI_Irecv(base + offset, chunk, MPI_BYTE, srcRank, PHASE3_PAYLOAD_TAG, this->comm, &req);
                requests.push_back(req);
                offset += static_cast<size_t>(chunk);
                remaining -= static_cast<size_t>(chunk);
            }
        }
        for(size_t k = 0; k < destCount; ++k)
        {
            const size_t i = (destStartIdx + k) % destCount;
            const size_t sBytes = static_cast<size_t>(sendByteCounts[i]);
            const int destRank = replyDestPeers[i];
            if(sBytes == 0 || destRank == this->rank)
            {
                continue;
            }
            const char *const base = sendBase + sendOffsets[i];
            size_t remaining = sBytes;
            size_t offset = 0;
            while(remaining > 0)
            {
                const int chunk = static_cast<int>(std::min(remaining, CHUNK_MAX));
                MPI_Request req;
                MPI_Isend(base + offset, chunk, MPI_BYTE, destRank, PHASE3_PAYLOAD_TAG, this->comm, &req);
                requests.push_back(req);
                offset += static_cast<size_t>(chunk);
                remaining -= static_cast<size_t>(chunk);
            }
        }
        if(not requests.empty())
        {
            MPI_Waitall(static_cast<int>(requests.size()),
                        requests.data(), MPI_STATUSES_IGNORE);
        }

        for(size_t i = 0; i < expectedReplyPeers.size(); ++i)
        {
            const size_t rBytes = static_cast<size_t>(recvByteCounts[i]);
            if(rBytes == 0)
            {
                continue;
            }
            const int srcRank = expectedReplyPeers[i];
            const size_t bytesRead = MPI_extract_sparse_payload(recvBuf, answersFromRanks[srcRank], recvOffsets[i], rBytes);
            assert(bytesRead == rBytes);
            (void)bytesRead;
        }
    }
    const double answerExchangeSeconds = secondsSince(start);
    batch.communicatingSeconds += answerExchangeSeconds;
    if(Trace != nullptr)
    {
        Trace->DrainSeconds += answerExchangeSeconds;
    }

    // The values, by rank in the order of recvProcessorsRanks (a rank that sent values for the first time last)
    const auto rearrangeStart = TraceClock::now();
    size_t answersReceived = 0;
    for(int rank = 0; rank < this->size; ++rank)
    {
        answersReceived += answersFromRanks[rank].size();
        const bool sentValues = std::any_of(answersFromRanks[rank].begin(), answersFromRanks[rank].end(), [](const SubAnswer &answer) { return not answer.result.empty(); });
        if(sentValues and std::find(this->recvProcessorsRanks.begin(), this->recvProcessorsRanks.end(), rank) == this->recvProcessorsRanks.end())
        {
            this->recvProcessorsRanks.push_back(rank);
            this->recvData.emplace_back();
        }
    }
    for(size_t i = 0; i < this->recvProcessorsRanks.size(); ++i)
    {
        const int rank = this->recvProcessorsRanks[i];
        this->recvData[i].clear();
        for(SubAnswer &answer : answersFromRanks[rank])
        {
            QueryInfo<QueryData, AnswerType> &query = batch.queriesAnswers[answer.parent_id];
            for(AnswerType &value : answer.result)
            {
                query.resultIndices.push_back(batch.result.size());
                this->recvData[i].push_back(batch.result.size());
                query.finalResults.push_back(value);
                batch.dataByRanks[rank].push_back(value);
                batch.result.push_back(std::move(value));
            }
        }
    }
    if(Trace != nullptr)
    {
        Trace->RearrangeSeconds += secondsSince(rearrangeStart);
        Trace->AnswersReceived = answersReceived;
    }
    return batch;
}

#endif // THREE_PHASES_QUERY_AGENT_HPP
